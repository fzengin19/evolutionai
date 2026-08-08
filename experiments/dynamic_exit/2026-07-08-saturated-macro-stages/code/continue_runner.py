"""Continue-training runner for the macro-stage dynamic-exit experiment.

Resumes the audited parent checkpoint and continues training one ARM at a
time under the base run's own regimen (same corpus, tokenizer, seq_len,
precision, sf_normuon with restored state, schedule-free), driving the
production TrainLoop via the composition-root factories. Nothing here is
imported by evolutionai/ (one-way rule).

Arms:
  continue_control -- the exact parent model continued normally
  dynamic_exit     -- function-preserving macro-stage migration (staged
                      recurrent wrapper; soft dense surrogate + ponder loss
                      in training; hard per-sample path measured at eval)

Fairness:
  - identical minibatch order per sampler seed (CRN); seed 0 keeps the
    checkpoint's own sampler triple, seed k re-seeds base_seed+1000k with the
    same cursor/epoch (still shared across arms).
  - the frozen validation stream comes from the checkpoint payload; a fixed
    hard-subset stream (hardest-20% unigram-surprisal dev windows) is built
    deterministically once and shared.
  - eval at step-0 (before any update) and every --eval-tokens (default 5M);
    equal-token is primary, wall-clock recorded at every eval point.
  - validation loss is PLAIN CE for both arms (the ponder term is a training
    objective component, never a quality metric); the dynamic arm's primary
    val number is the SOFT path (fully causal). Hard-path val loss is
    recorded separately as a deployment metric (its sequence-level halting
    decision aggregates over the window -- stated caveat).

Durability: atomic progress manifest (tmp+rename) at every eval; periodic
atomic per-arm checkpoints (derived checkpoints record parent path/SHA and
the migration id); each arm resumes independently from its own directory;
the parent checkpoint is never written.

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

from ponder_loss import PONDER_LAMBDA_DEFAULT, PonderCrossEntropyLoss
from staged_network import (
    RECURRENT_STAGES,
    migrate_to_staged,
    register_gate_params,
    stage_extra_macs_per_token,
)

REPO = Path(__file__).resolve().parents[4]
EXP_DIR = Path(__file__).resolve().parent.parent
RESULTS = EXP_DIR / "results"
BASE_CKPT = REPO / "runs" / "base" / "main" / "checkpoints" / "ckpt_step_0000157204.pt"
BASE_CKPT_SHA = "eeb58ff2308d1691ca36ef8f852764581b9926b3d891afd75b707f88dea6f4f6"
BASE_STEP = 157204
DATA_DIR = REPO / "data"
ARMS = ("continue_control", "dynamic_exit")

HARD_POOL_SEED = 778
HARD_CANDIDATES = 50_000
HARD_TOP_FRAC = 0.2

# Batch plan executed for EVERY arm (pre-registered execution amendment; the
# base plan is micro 128 x accum 1). The dynamic arm's dense soft surrogate
# runs every recurrent stage 3x under autograd (+16 extra block executions
# per step), so its activation footprint rules out micro 128 on the 16 GB
# card. micro 32 x accum 4 keeps tokens/step (32,768), the effective batch
# (128 windows/step) AND the exact window order (four sequential draws of 32
# consume the same permutation slice), so CRN and the swept lr remain valid.
# Applied uniformly to both arms; the measured cost report records the
# actual step times under this plan.
MICRO_BATCH_RUN = 32
ACCUM_RUN = 4


def parent_reference() -> dict:
    return {
        "parent_path": str(BASE_CKPT),
        "parent_sha256": BASE_CKPT_SHA,
        "parent_step": BASE_STEP,
    }


# ---------------------------------------------------------------------------
# Arm construction (order is load-bearing: build vanilla net + optimizer,
# strict-load the parent state into BOTH, then migrate/wrap, then add the
# fresh gate groups -- the restored optimizer state stays attached to the
# original parameter objects because the wrapper shares them)
# ---------------------------------------------------------------------------
def build_arm(arm: str, *, ponder_lambda: float = PONDER_LAMBDA_DEFAULT,
              device: str = "cuda") -> dict:
    assert arm in ARMS, arm
    assert BASE_CKPT.exists(), f"parent checkpoint missing: {BASE_CKPT}"
    spec = BASE_RUN_SPEC
    torch.manual_seed(int(spec.torch_seed))
    net = build_base_network(spec).to(device)
    if int(net.num_params) != int(spec.expected_param_count):
        raise RuntimeError("architecture drift vs spec; refusing")
    optimizer = SFNorMuonFactory(warmup=int(spec.warmup_steps)).build(
        net, lr=float(spec.lr), new_params=None,
        weight_decay=float(spec.weight_decay))
    store = AtomicCheckpointStore()
    restored = store.load(path=BASE_CKPT, net=net, optim=optimizer, scaler=None)
    if int(restored.get("step", -1)) != BASE_STEP:
        raise RuntimeError(f"unexpected parent step {restored.get('step')}")
    extra = dict(restored.get("extra", {}) or {})

    report: dict = {"arm": arm, **parent_reference()}
    if arm == "dynamic_exit":
        module, mig = migrate_to_staged(net)
        reg = register_gate_params(optimizer, mig["new_params"],
                                   warmup=NEW_BLOCK_WARMUP_STEPS)
        report.update(
            {k: v for k, v in mig.items() if k != "new_params"}, **reg,
            ponder_lambda=float(ponder_lambda),
            extra_macs_per_token_at_max_recurrence=stage_extra_macs_per_token(
                dim=int(spec.dim), ffn_mult=int(spec.ffn_mult),
                n_stage_blocks=8, extra_passes=2),
        )
        loss_fn = PonderCrossEntropyLoss(module, ponder_lambda=ponder_lambda)
    else:
        module = net
        report["migration_id"] = None
        loss_fn = CrossEntropyLoss()
    report["optimizer_param_count"] = int(sum(
        p.numel() for g in optimizer.param_groups for p in g["params"]))
    report["net_param_count"] = int(sum(p.numel() for p in module.parameters()))
    return {"net": net, "module": module, "optimizer": optimizer,
            "store": store, "extra": extra, "spec": spec,
            "loss_fn": loss_fn, "report": report}


# ---------------------------------------------------------------------------
# Fixed evaluation streams (identical recipe to the BP experiment so the
# hard-subset stream is the same distribution family; payload cached here)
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
    picked = picked.reshape(n_batches, batch_size)
    return {"seed": HARD_POOL_SEED, "seq_len": int(seq_len),
            "batch_size": int(batch_size), "n_batches": int(n_batches),
            "starts": [[int(s) for s in row] for row in picked]}


def hard_payload_starts(payload: dict) -> np.ndarray:
    """Return hard-validation starts as ``(n_batches, batch_size)``.

    Older interrupted runs may have cached the same starts as one flat list;
    accept and reshape that representation so resume remains durable.
    """
    starts = np.asarray(payload["starts"], dtype=np.int64)
    expected = (int(payload["n_batches"]), int(payload["batch_size"]))
    if starts.shape == (expected[0] * expected[1],):
        starts = starts.reshape(expected)
    elif starts.shape != expected:
        raise ValueError(
            f"hard validation starts must have shape {expected}; "
            f"got {starts.shape}"
        )
    return starts


def shared_hard_payload(spec, seq_len: int) -> dict:
    path = RESULTS / "hard_val_payload.json"
    if path.exists():
        payload = json.loads(path.read_text())
        starts = hard_payload_starts(payload)
        if payload["starts"] != starts.tolist():
            payload["starts"] = starts.tolist()
            atomic_write_text(path, json.dumps(payload))
        return payload
    payload = hard_val_payload(
        DATA_DIR / "dev.bin", vocab=int(spec.vocab_size), seq_len=seq_len,
        batch_size=int(spec.val_batch_size), n_batches=int(spec.val_batches))
    RESULTS.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(payload))
    return payload


# ---------------------------------------------------------------------------
# Dynamic-arm eval extras: hard-path metrics + gate/difficulty correlation
# ---------------------------------------------------------------------------
def hard_eval_metrics(module, val_stream, *, loss_fn, device: str,
                      autocast_dtype, perf_fast: bool) -> dict | None:
    """Hard-inference val loss + real pass statistics on the frozen stream.

    Deployment metric with a stated caveat: the per-sample halting decision
    aggregates gate scores over the whole window.
    """
    if not hasattr(module, "mode"):
        return None
    module.reset_hard_counters()
    module.mode = "hard"
    try:
        hard_loss = val_stream.evaluate(
            module, loss_fn=loss_fn, device=device,
            autocast_dtype=autocast_dtype, perf_fast=perf_fast)
    finally:
        module.mode = "soft"
    counters = {k: dict(v) for k, v in module.hard_counters.items()}
    stats = {k: dict(module.last_stage_stats.get(k, {}))
             for k in RECURRENT_STAGES}
    n_samples = counters["stage_a"]["pass_samples"][0]
    base_execs = 16 * max(n_samples, 1)
    extra_execs = sum(
        c["sample_block_execs"] - 4 * n_samples for c in counters.values())
    return {
        "hard_val_loss": float(hard_loss),
        "hard_counters": counters,
        "hard_stage_stats": stats,
        "hard_block_overhead_frac": float(extra_execs) / float(base_execs),
    }


@torch.no_grad()
def perwindow_gate_correlation(module, dev_corpus, payload: dict, *,
                               autocast_dtype, device: str = "cuda") -> dict | None:
    """Pearson r between per-window CE loss and per-window mean continue gate
    (soft path; run at the end of a dynamic arm)."""
    import torch.nn.functional as F
    if not hasattr(module, "last_window_gate"):
        return None
    starts = hard_payload_starts(payload)
    bs, n_b = int(payload["batch_size"]), int(payload["n_batches"])
    was_training = module.training
    module.eval()
    losses, gates = [], []
    for b in range(n_b):
        batch_starts = starts[b]
        assert batch_starts.shape == (bs,)
        x_np, y_np = dev_corpus.batch_from_starts(batch_starts)
        x = torch.as_tensor(x_np, device=device, dtype=torch.long)
        y = torch.as_tensor(y_np, device=device, dtype=torch.long)
        with torch.autocast(device_type="cuda", dtype=autocast_dtype):
            logits = module(x)
            per_win = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1),
                reduction="none").view(x.shape[0], -1).mean(dim=1)
        losses.append(per_win.float().cpu())
        stage_gates = [module.last_window_gate[k] for k in RECURRENT_STAGES
                       if k in module.last_window_gate]
        if not stage_gates:
            if was_training:
                module.train()
            return None
        gates.append(torch.stack(stage_gates).mean(dim=0))
    if was_training:
        module.train()
    lo = torch.cat(losses).numpy()
    ga = torch.cat(gates).numpy()
    if ga.std() < 1e-9:
        return {"pearson_r": 0.0, "note": "gates constant", "n": len(lo)}
    return {"pearson_r": float(np.corrcoef(lo, ga)[0, 1]), "n": len(lo),
            "loss_mean": float(lo.mean()), "gate_mean": float(ga.mean())}


# ---------------------------------------------------------------------------
# Run one arm x one sampler seed
# ---------------------------------------------------------------------------
def run_arm(arm: str, seed_idx: int, *, tokens: int, eval_tokens: int,
            ponder_lambda: float = PONDER_LAMBDA_DEFAULT,
            compile_model: bool | None = None, device: str = "cuda") -> dict:
    built = build_arm(arm, ponder_lambda=ponder_lambda, device=device)
    module, optimizer, store = built["module"], built["optimizer"], built["store"]
    extra, spec, train_loss_fn = built["extra"], built["spec"], built["loss_fn"]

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
    hard_payload = shared_hard_payload(spec, seq_len)
    hard_stream = FixedValStream.from_payload(dev_corpus, hard_payload)

    # -- loop ----------------------------------------------------------------
    eval_loss_fn = CrossEntropyLoss()  # val loss is plain CE for BOTH arms
    use_compile = bool(spec.compile_model) if compile_model is None else compile_model
    train_net = torch.compile(module) if use_compile else module
    telemetry_path = arm_dir / "telemetry.jsonl"

    class _Sink:
        def emit(self, event: dict) -> None:
            with telemetry_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, default=str) + "\n")

    loop = build_train_loop(
        net=train_net, corpus=train_corpus, optimizer=optimizer, schedule=None,
        loss_fn=train_loss_fn, grad_guard=NaNGuard(), device=device,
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
        arm_restored = store.load(path=arm_ckpts[-1], net=module,
                                  optim=optimizer, scaler=None)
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
        summary_path = arm_dir / "summary.json"
        if summary_path.exists():
            print(f"{arm}/seed{seed_idx}: already at {start_step}, nothing to do")
            return json.loads(summary_path.read_text())
        autocast = amp_dtype_for_name("bf16")
        corr = perwindow_gate_correlation(
            module, dev_corpus, hard_payload,
            autocast_dtype=autocast, device=device,
        )
        summary = {
            "arm": arm,
            "seed_idx": seed_idx,
            "history": val_history,
            "gate_difficulty_correlation": corr,
            "wall_s_total": 0.0,
            "resumed_complete": True,
        }
        atomic_write_text(summary_path, json.dumps(summary, indent=2))
        print(
            f"{arm}/seed{seed_idx}: already at {start_step}; "
            "missing summary rebuilt",
            flush=True,
        )
        return summary

    autocast = amp_dtype_for_name("bf16")
    t0 = time.perf_counter()
    manifest_path = arm_dir / "progress.json"

    def _eval_point(step: int) -> None:
        val = val_stream.evaluate(module, loss_fn=eval_loss_fn, device=device,
                                  autocast_dtype=autocast,
                                  perf_fast=bool(spec.perf_fast))
        hard_subset = hard_stream.evaluate(module, loss_fn=eval_loss_fn,
                                           device=device,
                                           autocast_dtype=autocast,
                                           perf_fast=bool(spec.perf_fast))
        soft_stats = ({k: dict(module.last_stage_stats.get(k, {}))
                       for k in RECURRENT_STAGES}
                      if hasattr(module, "last_stage_stats") else None)
        hard_metrics = hard_eval_metrics(
            module, val_stream, loss_fn=eval_loss_fn, device=device,
            autocast_dtype=autocast, perf_fast=bool(spec.perf_fast))
        rel_tokens = (step - BASE_STEP) * tokens_per_step
        entry = {"step": int(step), "rel_tokens": int(rel_tokens),
                 "val_loss": float(val), "hard_subset_val_loss": float(hard_subset),
                 "wall_s": round(time.perf_counter() - t0, 1),
                 "soft_stage_stats": soft_stats,
                 "hard_metrics": hard_metrics}
        val_history.append(entry)
        atomic_write_text(manifest_path, json.dumps({
            "arm": arm, "seed_idx": seed_idx, "base_step": BASE_STEP,
            **parent_reference(),
            "tokens_per_step": tokens_per_step, "target_tokens": int(tokens),
            "adapter": {k: v for k, v in built["report"].items()},
            "batch_plan_base": dict(bp),
            "batch_plan_executed": {"micro_batch": micro_batch,
                                    "accum_steps": accum, "seq_len": seq_len},
            "history": val_history}, indent=2))
        hard_note = ""
        if hard_metrics:
            hard_note = (f" hardpath {hard_metrics['hard_val_loss']:.4f} "
                         f"(+{hard_metrics['hard_block_overhead_frac']*100:.1f}% blk)")
        print(f"  [{arm}/seed{seed_idx}] step {step} (+{rel_tokens/1e6:.1f}M tok) "
              f"val {val:.4f} hardsubset {hard_subset:.4f}{hard_note}", flush=True)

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
                **parent_reference(),
                "migration_id": built["report"].get("migration_id"),
                "run_spec": asdict(spec),
                "batch_plan": {"micro_batch": micro_batch,
                               "accum_steps": accum, "seq_len": seq_len},
                "consumed_tokens": int(step) * tokens_per_step,
                "adapter": {k: v for k, v in built["report"].items()},
                "val_history": val_history,
                "val_stream": val_stream.payload(),
                "sampler_state": train_corpus.get_sampler_state()}

    driver = PeriodicCheckpointDriver(
        loop=loop, store=store, net=module, optimizer=optimizer,
        ckpt_dir=ckpt_dir, save_interval_s=1800.0, keep_last=1,
        extra_fn=_extra_fn)

    stop_path = arm_dir / "STOP"

    def _stop() -> bool:
        return stop_path.exists()

    def _on_progress(snap) -> None:
        step = int(getattr(snap, "step", 0))
        relative_step = step - BASE_STEP
        if hasattr(module, "set_relative_step"):
            module.set_relative_step(relative_step)
        if relative_step % 50 == 0:
            alpha_note = ""
            if hasattr(module, "ramp_alpha"):
                alpha_note = f" alpha {float(module.ramp_alpha):.3f}"
            print(
                f"  [{arm}/seed{seed_idx}] step {step} "
                f"(+{relative_step * tokens_per_step / 1e6:.1f}M tok) "
                f"train {float(snap.loss):.4f}{alpha_note}",
                flush=True,
            )
        if (step - BASE_STEP) % eval_every == 0:
            _maybe_eval(step)

    result = driver.run(total_steps=remaining, start_step=start_step,
                        on_progress=_on_progress, stop_flag=_stop)
    done_step = start_step + int(result.steps_used)
    _maybe_eval(done_step)
    # Closing checkpoint so an interrupted or completed arm resumes exactly.
    store.save(path=ckpt_dir / f"ckpt_step_{done_step:010d}.pt", net=module,
               optim=optimizer, scaler=None, step=done_step,
               extra=driver.runtime_extra(done_step))

    corr = perwindow_gate_correlation(module, dev_corpus, hard_payload,
                                      autocast_dtype=autocast, device=device)
    summary = {"arm": arm, "seed_idx": seed_idx, "history": val_history,
               "gate_difficulty_correlation": corr,
               "wall_s_total": round(time.perf_counter() - t0, 1)}
    atomic_write_text(arm_dir / "summary.json", json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Bounded cost report (mandatory test; NOT a long run). Training-surrogate
# cost (the honest dense-recurrence price) and hard-inference cost are
# measured and reported SEPARATELY.
# ---------------------------------------------------------------------------
def cost_report(arms: list[str], *, timed_steps: int = 30,
                device: str = "cuda") -> dict:
    # In-process measurement of ONE arm. main() measures each arm in a FRESH
    # subprocess (dynamo recompile-limit order-contaminates shared-process
    # measurements; established in the BP experiment) and merges.
    out = {}
    for arm in arms:
        built = build_arm(arm, device=device)
        module, optimizer = built["module"], built["optimizer"]
        spec, extra = built["spec"], built["extra"]
        bp = extra["batch_plan"]
        seq_len = int(bp["seq_len"])
        train_corpus = ShuffledSinglePassCorpus(
            DATA_DIR / "data.bin", vocab_size=int(spec.vocab_size),
            seed=int(spec.torch_seed))
        train_corpus.set_seq_len(seq_len)
        train_corpus.batch_size = MICRO_BATCH_RUN
        train_corpus.set_sampler_state(extra["sampler_state"])
        loop = build_train_loop(
            net=torch.compile(module), corpus=train_corpus,
            optimizer=optimizer, schedule=None, loss_fn=built["loss_fn"],
            grad_guard=NaNGuard(), device=device, val_corpus=None,
            eval_every=0, perf_fast=bool(spec.perf_fast), amp_dtype="bf16",
            accum_steps=ACCUM_RUN, checkpoint_blocks=False)
        loop.set_step_offset(BASE_STEP)
        warm = loop.run_segment(steps=10)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        seg = loop.run_segment(steps=timed_steps)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        used = int(seg.steps_used)
        assert used == timed_steps, f"{arm}: segment stopped early ({used})"
        tokens_per_step = MICRO_BATCH_RUN * ACCUM_RUN * seq_len
        entry = {
            "params_total": built["report"]["net_param_count"],
            "added_params": built["report"].get("added_param_count", 0),
            "steps_timed": used,
            "warmup_steps_used": int(warm.steps_used),
            "closing_loss": round(float(seg.closing_loss), 4),
            "train_step_time_s": round(dt / used, 4),
            "train_tokens_per_sec": round(used * tokens_per_step / dt),
            "train_peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20),
            "adapter": {k: v for k, v in built["report"].items()
                        if k not in ("net_param_count",)},
        }
        entry.update(_inference_cost(module, extra, spec, device=device))
        out[arm] = entry
        del built, module, optimizer, loop
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def _inference_cost(module, extra, spec, *, device: str,
                    n_batches: int = 20) -> dict:
    """Eager forward-only latency: soft path, and (dynamic arm) the hard path
    at the current gates (init = all-halt) plus a forced-all-continue upper
    bound. Proves the hard path's REAL skipping in wall-clock terms."""
    dev_corpus = MemmapCorpus(DATA_DIR / "dev.bin", vocab_size=int(spec.vocab_size))
    seq_len = int(extra["batch_plan"]["seq_len"])
    dev_corpus.set_seq_len(seq_len)
    dev_corpus.batch_size = MICRO_BATCH_RUN
    stream = FixedValStream.from_payload(dev_corpus, extra["val_stream"])
    batches = []
    for i, (x_np, _) in enumerate(stream.batches()):
        if i >= n_batches:
            break
        batches.append(torch.as_tensor(x_np, device=device, dtype=torch.long))
    autocast = amp_dtype_for_name("bf16")
    module.eval()

    def timed(tag_mode: str | None) -> float:
        if tag_mode is not None:
            module.mode = tag_mode
        for x in batches[:3]:  # warmup
            with torch.autocast(device_type="cuda", dtype=autocast):
                module(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for x in batches:
            with torch.autocast(device_type="cuda", dtype=autocast):
                module(x)
        torch.cuda.synchronize()
        if tag_mode is not None:
            module.mode = "soft"
        return (time.perf_counter() - t0) / len(batches)

    report = {"prefill_batch": {"batch_size": MICRO_BATCH_RUN,
                                "seq_len": seq_len, "n_batches": len(batches)}}
    report["forward_soft_s"] = round(timed("soft" if hasattr(module, "mode")
                                           else None), 4)
    if hasattr(module, "mode"):
        module.reset_hard_counters()
        report["forward_hard_allhalt_s"] = round(timed("hard"), 4)
        report["hard_allhalt_counters"] = {
            k: dict(v) for k, v in module.hard_counters.items()}
        # Forced-continue upper bound: bias high => every sample continues.
        saved = [(g.proj.bias.detach().clone()) for g in
                 (module.gate_a, module.gate_b)]
        for g in (module.gate_a, module.gate_b):
            g.proj.bias.fill_(10.0)
        module.reset_hard_counters()
        report["forward_hard_allcontinue_s"] = round(timed("hard"), 4)
        report["hard_allcontinue_counters"] = {
            k: dict(v) for k, v in module.hard_counters.items()}
        for g, b in zip((module.gate_a, module.gate_b), saved):
            g.proj.bias.copy_(b)
        module.reset_hard_counters()
    module.train()
    return report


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
    ap.add_argument("--ponder-lambda", type=float, default=PONDER_LAMBDA_DEFAULT)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--cost-report", action="store_true",
                    help="bounded step-time/VRAM measurement, no training run")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "GPU mandatory"
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.cost_report:
        if args.arm:
            rep = cost_report([args.arm])
            atomic_write_text(RESULTS / f"cost_report_{args.arm}.json",
                              json.dumps(rep, indent=2))
            print(json.dumps(rep, indent=2))
            return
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
        cc = merged["continue_control"]["train_step_time_s"]
        dyn = merged["dynamic_exit"]["train_step_time_s"]
        merged["calibration"] = {
            "training_surrogate_extra_step_time_s": round(dyn - cc, 4),
            "training_surrogate_overhead_frac": round((dyn - cc) / cc, 4),
            "note": ("each arm measured in a fresh process; the soft dense "
                     "surrogate pays the maximum recurrence cost by design -- "
                     "hard-inference costs are the forward_* entries"),
        }
        atomic_write_text(RESULTS / "cost_report.json",
                          json.dumps(merged, indent=2))
        print(json.dumps(merged, indent=2))
        return
    assert args.arm, "--arm is required for a training run"
    for seed_idx in parse_seeds(args.seeds):
        run_arm(args.arm, seed_idx, tokens=int(args.tokens),
                eval_tokens=int(args.eval_tokens),
                ponder_lambda=float(args.ponder_lambda),
                compile_model=False if args.no_compile else None)


if __name__ == "__main__":
    main()
