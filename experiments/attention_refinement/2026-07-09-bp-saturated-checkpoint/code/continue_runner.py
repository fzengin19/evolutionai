"""Continue-training runner for the saturated-checkpoint BP experiment.

Resumes the audited base checkpoint and continues training one ARM at a time
under the base run's own regimen (same corpus, tokenizer, seq_len, batch plan,
bf16, sf_normuon with restored state, no schedule -- schedule-free), driving
the production TrainLoop via the composition-root factories. Nothing here is
imported by evolutionai/ (one-way rule).

Arms:
  continue_control  -- checkpoint continued unchanged (mandatory baseline)
  bp_adaptive_t4    -- hop_adapter attached to softmax blocks (zero-shock)
  width_control     -- function-preserving FFN widening (built for parity and
                       cost calibration; NOT part of the first campaign)

Fairness:
  - identical minibatch order per sampler seed (CRN): the shuffled single-pass
    sampler is deterministic in (base_seed, epoch, cursor); every arm restores
    the SAME triple. Seed index 0 keeps the checkpoint's own triple (the exact
    continuation the base run would have done); seed index k re-seeds
    base_seed+1000k with the same cursor/epoch (a different deterministic
    continuation, still shared across arms).
  - the frozen validation stream comes from the checkpoint payload; a fixed
    hard-subset stream (hardest-20% unigram-surprisal dev windows) is built
    deterministically and shared.
  - eval at step-0 (before any update) and every --eval-tokens (default 5M);
    equal-token is primary, wall-clock recorded at every eval point.

Durability: atomic progress manifest (tmp+rename) at every eval; periodic
atomic checkpoints per arm; each arm resumes independently from its own
directory (the base checkpoint itself is never written).

This script LAUNCHES nothing by itself; the user runs it per arm/seed. See
runbook.md for the exact commands.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.data.corpus import MemmapCorpus, ShuffledSinglePassCorpus
from evolutionai.orchestration.wiring import build_base_network, build_train_loop
from evolutionai.runtime.atomic_io import atomic_write_text
from evolutionai.runtime.precision import amp_dtype_for_name
from evolutionai.training.checkpoint import AtomicCheckpointStore
from evolutionai.training.fixed_val_stream import FixedValStream
from evolutionai.training.grad_guard import NaNGuard
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer.sf_normuon import (
    NEW_BLOCK_WARMUP_STEPS,
    SFNorMuonFactory,
)
from evolutionai.training.periodic_checkpoint import PeriodicCheckpointDriver

from hop_adapter import (
    HopSoftmaxAttention,
    attach_hop_adapters,
    gate_stats,
    hop_extra_macs_per_token,
    register_hop_params,
)
from width_adapter import channels_for_cost, expand_optimizer_state, widen_ffn

REPO = Path(__file__).resolve().parents[4]
EXP_DIR = Path(__file__).resolve().parent.parent
RESULTS = EXP_DIR / "results"
BASE_CKPT = REPO / "runs" / "base" / "main" / "checkpoints" / "ckpt_step_0000157204.pt"
BASE_CKPT_SHA = "eeb58ff2308d1691ca36ef8f852764581b9926b3d891afd75b707f88dea6f4f6"
BASE_STEP = 157204
DATA_DIR = REPO / "data"
ARMS = ("continue_control", "bp_adaptive_t4", "width_control")

HARD_POOL_SEED = 778
HARD_CANDIDATES = 50_000
HARD_TOP_FRAC = 0.2
EOS_ID = 2

# Batch plan executed for EVERY arm (pre-registered deviation): the base plan
# is micro 128 x accum 1, but the hop branch's explicit attention weights OOM
# the 16 GB card at micro 128 (measured; the base alone already peaks ~14.5 GB).
# micro 64 x accum 2 keeps tokens/step (32,768), the effective batch (128
# windows/step) AND the exact window order (two sequential draws of 64 consume
# the same permutation slice), so CRN and the swept lr remain valid.
MICRO_BATCH_RUN = 64
ACCUM_RUN = 2

# width_control channels per layer = FLOP-MATCH to the hop branch (the same
# extra dense-matmul MACs/token spent on plain FFN width; channels_for_cost).
# The protocol's preferred TIME match (within 10% of bp's extra step time) is
# NOT achievable on this card: clean fresh-process measurements show bp's
# overhead is kernel-bound (+59ms/step, +10%) while FFN channels are almost
# free (64 channels: +6ms; the once-measured +391ms was a dynamo
# recompile-limit artifact of shared-process measurement). FLOP-match is the
# principled fallback and is GENEROUS to the control in parameters (+2.75M),
# i.e. conservative against the mechanism. Wall-time is reported separately.
WIDTH_EXTRA_PER_LAYER = 128


# ---------------------------------------------------------------------------
# Arm construction (order is load-bearing; see hop_adapter docstring)
# ---------------------------------------------------------------------------
def build_arm(arm: str, *, device: str = "cuda") -> dict:
    """vanilla net -> base optimizer -> LOAD base ckpt -> adapt -> new groups."""
    assert arm in ARMS, arm
    assert BASE_CKPT.exists(), f"base checkpoint missing: {BASE_CKPT}"
    spec = BASE_RUN_SPEC
    torch.manual_seed(int(spec.torch_seed))
    net = build_base_network(spec).to(device)
    if int(net.num_params) != int(spec.expected_param_count):
        raise RuntimeError("architecture drift vs spec; refusing")
    optimizer = SFNorMuonFactory(warmup=int(spec.warmup_steps)).build(
        net, lr=float(spec.lr), new_params=None, weight_decay=float(spec.weight_decay))
    store = AtomicCheckpointStore()
    restored = store.load(path=BASE_CKPT, net=net, optim=optimizer, scaler=None)
    if int(restored.get("step", -1)) != BASE_STEP:
        raise RuntimeError(f"unexpected base step {restored.get('step')}")
    extra = dict(restored.get("extra", {}) or {})

    adapter_report: dict = {"arm": arm}
    if arm == "bp_adaptive_t4":
        rep = attach_hop_adapters(net)
        reg = register_hop_params(optimizer, rep["new_params"],
                                  warmup=NEW_BLOCK_WARMUP_STEPS)
        adapter_report.update(
            {k: v for k, v in rep.items() if k != "new_params"}, **reg)
    elif arm == "width_control":
        spec_bp = extra["batch_plan"]
        target = hop_extra_macs_per_token(
            seq_len=int(spec_bp["seq_len"]), n_heads=int(spec.n_heads),
            head_dim=int(spec.head_dim), n_wrapped=4)
        flop_ch = channels_for_cost(target, dim=int(spec.dim),
                                    n_layers=int(spec.n_layers))
        # MEASURED-cost calibration; see WIDTH_EXTRA_PER_LAYER's comment.
        extra_ch = WIDTH_EXTRA_PER_LAYER
        rep = widen_ffn(net, extra_per_layer=extra_ch)
        expand_optimizer_state(optimizer, rep["swaps"])
        adapter_report.update({k: v for k, v in rep.items() if k != "swaps"},
                              target_extra_macs_per_token=target,
                              flop_matched_channels_reference=flop_ch)
    n_params = int(sum(p.numel() for g in optimizer.param_groups
                       for p in g["params"]))
    adapter_report["optimizer_param_count"] = n_params
    adapter_report["net_param_count"] = int(
        sum(p.numel() for p in net.parameters()))
    return {"net": net, "optimizer": optimizer, "store": store,
            "extra": extra, "spec": spec, "report": adapter_report}


# ---------------------------------------------------------------------------
# Fixed evaluation streams
# ---------------------------------------------------------------------------
def _token_surprisal(train_bin: Path, vocab: int) -> np.ndarray:
    arr = np.memmap(train_bin, dtype=np.uint16, mode="r")
    counts = np.zeros(vocab, dtype=np.int64)
    for off in range(0, 100_000_000, 10_000_000):
        counts += np.bincount(arr[off:off + 10_000_000], minlength=vocab)
    p = (counts + 1.0) / (counts.sum() + vocab)
    return (-np.log(p)).astype(np.float32)


def hard_val_payload(dev_bin: Path, *, vocab: int, seq_len: int,
                     batch_size: int, n_batches: int) -> dict:
    """Fixed hardest-20% dev windows (mean unigram surprisal), deterministic."""
    surp = _token_surprisal(DATA_DIR / "data.bin", vocab)
    arr = np.memmap(dev_bin, dtype=np.uint16, mode="r")
    max_start = len(arr) - seq_len - 1
    rng = np.random.default_rng(HARD_POOL_SEED)
    starts = np.unique(rng.integers(0, max_start, size=HARD_CANDIDATES,
                                    dtype=np.int64))
    scores = np.empty(len(starts), dtype=np.float32)
    offs = np.arange(seq_len)
    for i in range(0, len(starts), 20_000):
        chunk = starts[i:i + 20_000]
        scores[i:i + len(chunk)] = surp[arr[chunk[:, None] + offs]].mean(axis=1)
    order = np.argsort(scores)
    pool = starts[order[-max(1, int(len(starts) * HARD_TOP_FRAC)):]]
    picked = rng.choice(pool, size=n_batches * batch_size, replace=False)
    return {"seed": HARD_POOL_SEED, "seq_len": int(seq_len),
            "batch_size": int(batch_size), "n_batches": int(n_batches),
            "starts": [int(s) for s in picked]}


@torch.no_grad()
def perwindow_gate_correlation(net, dev_corpus, payload: dict, *,
                               autocast_dtype, device: str = "cuda") -> dict | None:
    """Pearson r between per-window val loss and per-window mean |gate|."""
    import torch.nn.functional as F
    starts = payload["starts"]
    bs, n_b = int(payload["batch_size"]), int(payload["n_batches"])
    losses, gates = [], []
    was_training = net.training
    net.eval()
    for b in range(n_b):
        batch_starts = np.asarray(starts[b * bs:(b + 1) * bs], dtype=np.int64)
        x, y = dev_corpus.batch_from_starts(batch_starts)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=autocast_dtype):
            logits = net(x)
            l = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1),
                reduction="none").view(x.shape[0], -1).mean(dim=1)
        losses.append(l.float().cpu())
        layer_gates = [blk.new.attention.last_window_gate
                       for blk in net.blocks
                       if isinstance(getattr(getattr(blk, "new", blk),
                                             "attention", None),
                                     HopSoftmaxAttention)]
        if not layer_gates:
            if was_training:
                net.train()
            return None
        gates.append(torch.stack(layer_gates).mean(dim=0))
    if was_training:
        net.train()
    lo = torch.cat(losses).numpy()
    ga = torch.cat(gates).numpy()
    if ga.std() < 1e-9:
        return {"pearson_r": 0.0, "note": "gates constant", "n": len(lo)}
    r = float(np.corrcoef(lo, ga)[0, 1])
    return {"pearson_r": r, "n": len(lo),
            "loss_mean": float(lo.mean()), "gate_mean": float(ga.mean())}


# ---------------------------------------------------------------------------
# Run one arm x one sampler seed
# ---------------------------------------------------------------------------
def run_arm(arm: str, seed_idx: int, *, tokens: int, eval_tokens: int,
            compile_model: bool | None = None, device: str = "cuda") -> dict:
    built = build_arm(arm, device=device)
    net, optimizer, store = built["net"], built["optimizer"], built["store"]
    extra, spec = built["extra"], built["spec"]

    bp = extra["batch_plan"]
    seq_len = int(bp["seq_len"])
    micro_batch, accum = MICRO_BATCH_RUN, ACCUM_RUN
    assert micro_batch * accum == int(bp["micro_batch"]) * int(bp["accum_steps"]), \
        "executed plan must preserve the base effective batch"
    tokens_per_step = micro_batch * accum * seq_len
    total_steps = max(1, round(tokens / tokens_per_step))
    eval_every = max(1, round(eval_tokens / tokens_per_step))

    arm_dir = RESULTS / arm / f"seed{seed_idx}"
    ckpt_dir = arm_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # -- corpora + CRN sampler state ---------------------------------------
    train_corpus = ShuffledSinglePassCorpus(
        DATA_DIR / "data.bin", vocab_size=int(spec.vocab_size),
        seed=int(spec.torch_seed))
    train_corpus.set_seq_len(seq_len)
    dev_corpus = MemmapCorpus(DATA_DIR / "dev.bin", vocab_size=int(spec.vocab_size))
    dev_corpus.set_seq_len(seq_len)
    train_corpus.batch_size = micro_batch
    dev_corpus.batch_size = micro_batch

    sampler_state = dict(extra["sampler_state"])
    if seed_idx != 0:
        sampler_state["base_seed"] = int(sampler_state["base_seed"]) + 1000 * seed_idx
    train_corpus.set_sampler_state(sampler_state)

    val_stream = FixedValStream.from_payload(dev_corpus, extra["val_stream"])
    hard_payload_path = RESULTS / "hard_val_payload.json"
    if hard_payload_path.exists():
        hard_payload = json.loads(hard_payload_path.read_text())
    else:
        hard_payload = hard_val_payload(
            DATA_DIR / "dev.bin", vocab=int(spec.vocab_size), seq_len=seq_len,
            batch_size=int(spec.val_batch_size), n_batches=int(spec.val_batches))
        atomic_write_text(hard_payload_path, json.dumps(hard_payload))
    hard_stream = FixedValStream.from_payload(dev_corpus, hard_payload)

    # -- loop ----------------------------------------------------------------
    loss_fn = CrossEntropyLoss()
    use_compile = bool(spec.compile_model) if compile_model is None else compile_model
    train_net = torch.compile(net) if use_compile else net
    telemetry_path = arm_dir / "telemetry.jsonl"

    class _Sink:
        def emit(self, event: dict) -> None:
            with telemetry_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, default=str) + "\n")

    loop = build_train_loop(
        net=train_net, corpus=train_corpus, optimizer=optimizer, schedule=None,
        loss_fn=loss_fn, grad_guard=NaNGuard(), device=device,
        val_corpus=dev_corpus, eval_every=0, perf_fast=bool(spec.perf_fast),
        amp_dtype="bf16", accum_steps=accum, checkpoint_blocks=not use_compile,
        telemetry_sink=_Sink())
    if seed_idx == 0:
        PeriodicCheckpointDriver.apply_rng(extra, loop)
    else:
        torch.manual_seed(int(spec.torch_seed) + seed_idx)

    # -- resume this arm if it already progressed ---------------------------
    start_step = BASE_STEP
    val_history: list = []
    arm_ckpts = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
    if arm_ckpts:
        arm_restored = store.load(path=arm_ckpts[-1], net=net, optim=optimizer,
                                  scaler=None)
        start_step = int(arm_restored["step"])
        arm_extra = dict(arm_restored.get("extra", {}) or {})
        val_history = list(arm_extra.get("val_history", []))
        ss = arm_extra.get("sampler_state")
        if ss:
            train_corpus.set_sampler_state(ss)
        PeriodicCheckpointDriver.apply_rng(arm_extra, loop)
    end_step = BASE_STEP + total_steps
    remaining = end_step - start_step
    if remaining <= 0:
        print(f"{arm}/seed{seed_idx}: already at {start_step}, nothing to do")
        return {"already_done": True}

    autocast = amp_dtype_for_name("bf16")
    t0 = time.perf_counter()
    manifest_path = arm_dir / "progress.json"

    def _eval_point(step: int) -> None:
        val = val_stream.evaluate(net, loss_fn=loss_fn, device=device,
                                  autocast_dtype=autocast,
                                  perf_fast=bool(spec.perf_fast))
        hard = hard_stream.evaluate(net, loss_fn=loss_fn, device=device,
                                    autocast_dtype=autocast,
                                    perf_fast=bool(spec.perf_fast))
        rel_tokens = (step - BASE_STEP) * tokens_per_step
        entry = {"step": int(step), "rel_tokens": int(rel_tokens),
                 "val_loss": float(val), "hard_val_loss": float(hard),
                 "wall_s": round(time.perf_counter() - t0, 1),
                 "gate_layers": gate_stats(net) or None}
        val_history.append(entry)
        atomic_write_text(manifest_path, json.dumps({
            "arm": arm, "seed_idx": seed_idx, "base_step": BASE_STEP,
            "tokens_per_step": tokens_per_step, "target_tokens": int(tokens),
            "adapter": {k: v for k, v in built["report"].items()},
            "batch_plan_base": dict(bp),
            "batch_plan_executed": {"micro_batch": micro_batch,
                                    "accum_steps": accum, "seq_len": seq_len},
            "history": val_history}, indent=2))
        print(f"  [{arm}/seed{seed_idx}] step {step} (+{rel_tokens/1e6:.1f}M tok) "
              f"val {val:.4f} hard {hard:.4f}", flush=True)

    eval_state = {"last": start_step if start_step > BASE_STEP else BASE_STEP - 1}

    def _maybe_eval(step: int) -> None:
        if step <= eval_state["last"]:
            return
        eval_state["last"] = step
        _eval_point(step)

    if start_step == BASE_STEP:
        _maybe_eval(BASE_STEP)   # step-0 (pre-update) shared reference point

    def _extra_fn(step: int) -> dict:
        return {"arm": arm, "seed_idx": seed_idx,
                "run_spec": asdict(spec),
                "batch_plan": {"micro_batch": micro_batch,
                               "accum_steps": accum, "seq_len": seq_len},
                "consumed_tokens": int(step) * tokens_per_step,
                "adapter": {k: v for k, v in built["report"].items()},
                "val_history": val_history,
                "val_stream": val_stream.payload(),
                "sampler_state": train_corpus.get_sampler_state()}

    driver = PeriodicCheckpointDriver(
        loop=loop, store=store, net=net, optimizer=optimizer, ckpt_dir=ckpt_dir,
        save_interval_s=1800.0, keep_last=1, extra_fn=_extra_fn)

    stop_path = arm_dir / "STOP"

    def _stop() -> bool:
        return stop_path.exists()

    def _on_progress(snap) -> None:
        step = int(getattr(snap, "step", 0))
        if (step - BASE_STEP) % eval_every == 0:
            _maybe_eval(step)

    result = driver.run(total_steps=remaining, start_step=start_step,
                        on_progress=_on_progress, stop_flag=_stop)
    done_step = start_step + int(result.steps_used)
    _maybe_eval(done_step)
    # Closing checkpoint so an interrupted or completed arm resumes exactly.
    store.save(path=ckpt_dir / f"ckpt_step_{done_step:010d}.pt", net=net,
               optim=optimizer, scaler=None, step=done_step,
               extra=driver.runtime_extra(done_step))

    corr = perwindow_gate_correlation(net, dev_corpus, hard_payload,
                                      autocast_dtype=autocast, device=device)
    summary = {"arm": arm, "seed_idx": seed_idx, "history": val_history,
               "gate_difficulty_correlation": corr,
               "wall_s_total": round(time.perf_counter() - t0, 1)}
    atomic_write_text(arm_dir / "summary.json", json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Bounded cost report (mandatory test 9; NOT a long run)
# ---------------------------------------------------------------------------
def cost_report(arms: list[str], *, timed_steps: int = 30,
                device: str = "cuda") -> dict:
    # In-process measurement. NOTE: measuring several arms in ONE process is
    # order-contaminated (dynamo recompile-limit pushes later arms to eager;
    # measured +65% on the third arm). main() therefore measures each arm in
    # a FRESH subprocess and merges.
    out = {}
    for arm in arms:
        built = build_arm(arm, device=device)
        net, optimizer = built["net"], built["optimizer"]
        spec, extra = built["spec"], built["extra"]
        bp = extra["batch_plan"]
        train_corpus = ShuffledSinglePassCorpus(
            DATA_DIR / "data.bin", vocab_size=int(spec.vocab_size),
            seed=int(spec.torch_seed))
        train_corpus.set_seq_len(int(bp["seq_len"]))
        train_corpus.batch_size = MICRO_BATCH_RUN
        train_corpus.set_sampler_state(extra["sampler_state"])
        loop = build_train_loop(
            net=torch.compile(net), corpus=train_corpus, optimizer=optimizer,
            schedule=None, loss_fn=CrossEntropyLoss(), grad_guard=NaNGuard(),
            device=device, val_corpus=None, eval_every=0,
            perf_fast=bool(spec.perf_fast), amp_dtype="bf16",
            accum_steps=ACCUM_RUN, checkpoint_blocks=False)
        loop.set_step_offset(BASE_STEP)
        # Warmup until the per-step time stabilises (torch.compile + cuBLAS
        # autotune are one-time costs that must not contaminate the reading).
        warm = loop.run_segment(steps=10)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        seg = loop.run_segment(steps=timed_steps)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        used = int(seg.steps_used)
        assert used == timed_steps, f"{arm}: segment stopped early ({used})"
        tokens_per_step = MICRO_BATCH_RUN * ACCUM_RUN * int(bp["seq_len"])
        out[arm] = {
            "params_total": built["report"]["net_param_count"],
            "added_params": built["report"].get("added_param_count", 0),
            "steps_timed": used,
            "warmup_steps_used": int(warm.steps_used),
            "closing_loss": round(float(seg.closing_loss), 4),
            "step_time_s": round(dt / used, 4),
            "tokens_per_sec": round(used * tokens_per_step / dt),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20),
            "adapter": {k: v for k, v in built["report"].items()
                        if k not in ("net_param_count",)},
        }
        del built, net, optimizer, loop
        torch.cuda.empty_cache()
    return out


def parse_seeds(s: str) -> list[int]:
    if "-" in s:
        lo, hi = s.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in s.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seeds", default="0-2", help="sampler seed indices")
    ap.add_argument("--tokens", type=float, default=50e6)
    ap.add_argument("--eval-tokens", type=float, default=5e6)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--cost-report", action="store_true",
                    help="bounded step-time/VRAM measurement, no training run")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "GPU mandatory"
    if args.cost_report:
        if args.arm:
            rep = cost_report([args.arm])
            atomic_write_text(RESULTS / f"cost_report_{args.arm}.json",
                              json.dumps(rep, indent=2))
            print(json.dumps(rep, indent=2))
            return
        # One FRESH process per arm: comparable clean-dynamo measurements.
        import subprocess
        import sys as _sys
        merged: dict = {}
        for arm in ARMS:
            r = subprocess.run(
                [_sys.executable, str(Path(__file__).resolve()),
                 "--cost-report", "--arm", arm],
                capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"cost report failed for {arm}: {r.stderr[-800:]}")
            merged.update(json.loads(
                (RESULTS / f"cost_report_{arm}.json").read_text()))
        cc = merged["continue_control"]["step_time_s"]
        bp_over = merged["bp_adaptive_t4"]["step_time_s"] - cc
        w_over = merged["width_control"]["step_time_s"] - cc
        merged["calibration"] = {
            "bp_extra_step_time_s": round(bp_over, 4),
            "width_extra_step_time_s": round(w_over, 4),
            "width_within_10pct_of_bp": abs(w_over - bp_over)
            <= 0.1 * max(abs(bp_over), 1e-9),
            "note": ("each arm measured in a fresh process (dynamo "
                     "recompile-limit order-contaminates shared-process "
                     "measurements); run-to-run noise ~+-20ms/step"),
        }
        atomic_write_text(RESULTS / "cost_report.json",
                          json.dumps(merged, indent=2))
        print(json.dumps(merged, indent=2))
        return
    assert args.arm, "--arm is required for a training run"
    for seed_idx in parse_seeds(args.seeds):
        run_arm(args.arm, seed_idx, tokens=int(args.tokens),
                eval_tokens=int(args.eval_tokens),
                compile_model=False if args.no_compile else None)


if __name__ == "__main__":
    main()
