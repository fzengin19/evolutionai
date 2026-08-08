#!/usr/bin/env python3
"""Base eta sweep runner (see ../protocol.md -- pre-registered).

In-process experiment code (plan section 3.9-A): drives the engine's own
modular pieces (`build_base_network`, `build_train_loop`,
`FixedValStream`, the central autofit engine via the A/B shared-plan
helper) and sets eta programmatically. No engine change, no production
flag.
"""

from __future__ import annotations

import os

# Must land before the FIRST torch import: the smoke run showed the
# binary-search probe fragments the caching allocator (3+ GiB reserved
# but unallocated) and the live arm then OOMs on a contiguous block the
# probe proved fits. Expandable segments is the documented fix.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.data.corpus import MemmapCorpus
from evolutionai.data.manifest import ManifestError, verify_manifest
from evolutionai.orchestration.wiring import build_base_network, build_train_loop
from evolutionai.runtime.precision import amp_dtype_for_name
from evolutionai.training.fixed_val_stream import FixedValStream
from evolutionai.training.grad_guard import NaNGuard
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory

from experiments.ab_harness.shared_batch_plan import shared_batch_plan

EXP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path("data")

# 2026-07-02 amendment (user decision, see protocol.md): trimmed from
# {0.005, 0.01, 0.02, 0.04} to two points -- 0.005 already completed;
# then 0.02 diverged (invalid arm). AMENDMENT 4: the 200-step spot-check
# (code/run_short.py) showed 0.01 clearly ahead of 0.005 at step 200
# (5.632 vs 5.784), so the 0.01 arm from the ORIGINAL pre-registered set
# runs at the FULL budget; the decision below reads ALL completed arm
# files on disk, so the comparison still covers every finished arm.
ETAS = (0.01,)
ARM_TRAIN_SECONDS = 3300.0
EVAL_EVERY_STEPS = 200
CAL_WARMUP_STEPS = 4
CAL_MEASURE_STEPS = 8

SMOKE_ETAS = (0.01, 0.02)
SMOKE_STEPS = 30
SMOKE_EVAL_EVERY = 10


def _fresh_arm(spec, micro_batch: int, device: str):
    """Fresh net + corpora for one arm, CRN-identical across arms."""
    torch.manual_seed(int(spec.torch_seed))
    net = build_base_network(spec).to(device)
    train_corpus = MemmapCorpus(DATA_DIR / "data.bin", vocab_size=spec.vocab_size)
    train_corpus.set_seq_len(int(spec.seq_len))
    train_corpus.batch_size = int(micro_batch)
    dev_corpus = MemmapCorpus(DATA_DIR / "dev.bin", vocab_size=spec.vocab_size)
    dev_corpus.set_seq_len(int(spec.seq_len))
    dev_corpus.batch_size = int(micro_batch)
    return net, train_corpus, dev_corpus


def _release(*objs) -> None:
    for _ in objs:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_arm(
    *,
    spec,
    eta: float,
    plan,
    steps: int,
    eval_every: int,
    out_jsonl: Path,
    device: str,
) -> dict:
    """Train one arm for `steps`; return its summary dict."""
    net, train_corpus, dev_corpus = _fresh_arm(spec, plan.micro_batch, device)
    factory = SFNorMuonFactory()
    optimizer = factory.build(
        net, lr=float(eta), new_params=None,
        weight_decay=float(spec.weight_decay),
    )
    loss_fn = CrossEntropyLoss()
    loop = build_train_loop(
        net=net,
        corpus=train_corpus,
        optimizer=optimizer,
        schedule=None,  # sf_normuon is schedule-free
        loss_fn=loss_fn,
        grad_guard=NaNGuard(),
        device=device,
        val_corpus=dev_corpus,
        eval_every=0,  # eval is experiment-driven on the fixed stream
        perf_fast=bool(spec.perf_fast),
        amp_dtype="bf16",
        accum_steps=int(plan.accum_steps),
    )
    # CRN audit: digest of the first batch this arm will see.
    import numpy as np

    probe_rng = np.random.default_rng(0)
    first_x, _ = train_corpus.random_batch(int(plan.micro_batch), probe_rng)
    first_digest = hashlib.sha256(first_x.tobytes()).hexdigest()[:16]

    val_stream = FixedValStream.create(
        dev_corpus,
        n_batches=int(spec.val_batches),
        batch_size=int(spec.val_batch_size),
        seed=int(spec.val_stream_seed),
    )
    eval_autocast = amp_dtype_for_name("bf16")
    events: list[dict] = []
    val_curve: list[tuple[int, float]] = []
    t0 = time.perf_counter()

    def _emit(event: dict) -> None:
        events.append(event)
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, sort_keys=True) + "\n")
        print(f"[eta={eta}] {json.dumps(event, sort_keys=True)}", flush=True)

    def _eval(step: int) -> float:
        val = float(
            val_stream.evaluate(
                net, loss_fn=loss_fn, device=device,
                autocast_dtype=eval_autocast, perf_fast=bool(spec.perf_fast),
            )
        )
        val_curve.append((step, val))
        _emit(
            {
                "event": "val",
                "step": int(step),
                "val_loss": val,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "vram_reserved_gb": round(
                    torch.cuda.max_memory_reserved(device) / 1024**3, 3
                ) if torch.cuda.is_available() else None,
            }
        )
        return val

    def _on_progress(snap) -> None:
        step = int(getattr(snap, "step", 0))
        if step % eval_every == 0 and step > 0:
            _eval(step)

    _emit(
        {
            "event": "arm_start",
            "eta": float(eta),
            "steps": int(steps),
            "micro_batch": int(plan.micro_batch),
            "accum_steps": int(plan.accum_steps),
            "first_batch_digest": first_digest,
            "param_count": int(net.num_params),
        }
    )
    seg = loop.run_segment(steps=int(steps), on_progress=_on_progress)
    final_val = _eval(int(steps)) if (not val_curve or val_curve[-1][0] != steps) else val_curve[-1][1]
    first_val = val_curve[0][1] if val_curve else float("nan")
    import math

    # `TrainLoopImpl` terminates a segment EARLY on a step OOM instead of
    # crashing; an arm that did not complete its full step budget is
    # INVALID (unequal compute would poison the comparison).
    steps_used = int(getattr(seg, "steps_used", steps))
    valid = (
        math.isfinite(final_val)
        and final_val <= first_val
        and steps_used == int(steps)
    )
    summary = {
        "event": "arm_done",
        "eta": float(eta),
        "steps": int(steps),
        "steps_used": steps_used,
        "closing_train_loss": float(seg.closing_loss),
        "first_val": float(first_val),
        "final_val": float(final_val),
        "valid": bool(valid),
        "first_batch_digest": first_digest,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    _emit(summary)
    del loop, optimizer, net, train_corpus, dev_corpus, val_stream
    _release()
    return summary


def _calibrate_steps(spec, plan, device: str) -> tuple[int, float]:
    """sec/step at the pinned plan -> equal per-arm step budget."""
    net, train_corpus, dev_corpus = _fresh_arm(spec, plan.micro_batch, device)
    optimizer = SFNorMuonFactory().build(
        net, lr=0.01, new_params=None, weight_decay=float(spec.weight_decay),
    )
    loop = build_train_loop(
        net=net, corpus=train_corpus, optimizer=optimizer, schedule=None,
        loss_fn=CrossEntropyLoss(), grad_guard=NaNGuard(), device=device,
        val_corpus=dev_corpus, eval_every=0, perf_fast=bool(spec.perf_fast),
        amp_dtype="bf16", accum_steps=int(plan.accum_steps),
    )
    loop.run_segment(steps=CAL_WARMUP_STEPS)
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    loop.run_segment(steps=CAL_MEASURE_STEPS)
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    sec_per_step = (time.perf_counter() - t0) / CAL_MEASURE_STEPS
    del loop, optimizer, net, train_corpus, dev_corpus
    _release()
    steps = max(EVAL_EVERY_STEPS, int(ARM_TRAIN_SECONDS / sec_per_step))
    return steps, sec_per_step


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-registered base eta sweep.")
    parser.add_argument(
        "--smoke", action="store_true", default=False,
        help="Wiring check: 2 arms x 30 steps into results/smoke/.",
    )
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("run_sweep: CUDA is mandatory (GPU-only experiment).", file=sys.stderr)
        return 3
    try:
        verify_manifest(DATA_DIR)
    except ManifestError as exc:
        print(f"run_sweep: {exc}", file=sys.stderr)
        return 3

    spec = BASE_RUN_SPEC
    device = "cuda"
    results_dir = EXP_DIR / "results" / ("smoke" if args.smoke else "")
    results_dir.mkdir(parents=True, exist_ok=True)

    # -- ONE shared plan (FA-3). If a pinned plan.json already exists
    # (earlier arms ran under it), REUSE it verbatim: re-probing could
    # pick a different micro-batch and poison the cross-arm comparison.
    etas = SMOKE_ETAS if args.smoke else ETAS
    plan_path = results_dir / "plan.json"
    if not args.smoke and plan_path.exists():
        pinned = json.loads(plan_path.read_text(encoding="utf-8"))
        from evolutionai.training.batch_policy import build_batch_plan

        plan = build_batch_plan(
            target_tokens=int(pinned["plan"]["target_tokens_per_step"]),
            micro_batch=int(pinned["plan"]["micro_batch"]),
            seq_len=int(pinned["plan"]["seq_len"]),
        )
        steps_per_arm = int(pinned["steps_per_arm"])
        sec_per_step = float(pinned["sec_per_step"])
        eval_every = EVAL_EVERY_STEPS
        print(
            json.dumps({"event": "plan_reused", "micro_batch": plan.micro_batch,
                        "steps_per_arm": steps_per_arm}, sort_keys=True),
            flush=True,
        )
    else:
        torch.manual_seed(int(spec.torch_seed))
        probe_net = build_base_network(spec).to(device)
        if int(probe_net.num_params) != int(spec.expected_param_count):
            print(
                f"run_sweep: built {probe_net.num_params} params, spec expects "
                f"{spec.expected_param_count} -- architecture drift, refusing.",
                file=sys.stderr,
            )
            return 4
        plan = shared_batch_plan(
            [(probe_net, SFNorMuonFactory())],
            seq_len=int(spec.seq_len),
            perf_fast=bool(spec.perf_fast),
            device=device,
            target_vram_gb=float(spec.autofit_target_vram_gb),
            micro_batch_high=int(spec.autofit_micro_batch_high),
        )
        del probe_net
        _release()
        if args.smoke:
            steps_per_arm, sec_per_step = SMOKE_STEPS, float("nan")
            eval_every = SMOKE_EVAL_EVERY
        else:
            steps_per_arm, sec_per_step = _calibrate_steps(spec, plan, device)
            eval_every = EVAL_EVERY_STEPS

    if args.smoke or not plan_path.exists():
        plan_payload = {
            "plan": asdict(plan),
            "steps_per_arm": int(steps_per_arm),
            "sec_per_step": sec_per_step,
            "etas": list(etas),
            "gpu": torch.cuda.get_device_name(0),
            "spec": asdict(spec),
            "smoke": bool(args.smoke),
        }
        (results_dir / "plan.json").write_text(
            json.dumps(plan_payload, indent=2, sort_keys=True), encoding="utf-8",
        )
        print(json.dumps({"event": "plan_pinned", **{
            k: plan_payload[k] for k in ("steps_per_arm", "sec_per_step", "etas", "gpu")
        }, "micro_batch": plan.micro_batch}, sort_keys=True), flush=True)

    summaries: list[dict] = []
    for eta in etas:
        out = results_dir / f"eta_{str(eta).replace('.', 'p')}.jsonl"
        out.unlink(missing_ok=True)
        summaries.append(
            _run_arm(
                spec=spec, eta=float(eta), plan=plan,
                steps=int(steps_per_arm), eval_every=int(eval_every),
                out_jsonl=out, device=device,
            )
        )

    # -- pre-registered decision rule -------------------------------------
    # Decide across ALL completed arms on disk (not just this
    # invocation's): a trimmed or resumed sweep still compares every
    # finished arm. A file without an `arm_done` line is a partial arm
    # and is ignored.
    summaries = []
    for arm_file in sorted(results_dir.glob("eta_*.jsonl")):
        last_done = None
        for line in arm_file.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("event") == "arm_done":
                last_done = event
        if last_done is not None:
            summaries.append(last_done)
    digests = {s["first_batch_digest"] for s in summaries}
    valid = [s for s in summaries if s["valid"]]
    winner = None
    if valid:
        ranked = sorted(valid, key=lambda s: s["final_val"])
        winner = ranked[0]
        if len(ranked) > 1:
            top, second = ranked[0], ranked[1]
            rel = (second["final_val"] - top["final_val"]) / max(top["final_val"], 1e-12)
            if rel < 0.002 and second["eta"] < top["eta"]:
                winner = second
    decision = {
        "winner_eta": (winner["eta"] if winner else None),
        "winner_final_val": (winner["final_val"] if winner else None),
        "crn_first_batch_identical": len(digests) == 1,
        "arms": summaries,
        "steps_per_arm": int(steps_per_arm),
        "tie_rule": "top-two within 0.2% relative -> smaller eta",
        "smoke": bool(args.smoke),
    }
    (results_dir / "winner.json").write_text(
        json.dumps(decision, indent=2, sort_keys=True), encoding="utf-8",
    )
    print(json.dumps({"event": "sweep_done", **{
        k: decision[k] for k in ("winner_eta", "winner_final_val", "crn_first_batch_identical")
    }}, sort_keys=True), flush=True)
    return 0 if winner is not None else 4


if __name__ == "__main__":
    sys.exit(main())
