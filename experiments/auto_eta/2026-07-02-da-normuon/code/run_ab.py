#!/usr/bin/env python3
"""DA-NorMuon challenger arm + verdict vs the completed 0.005 baseline.

Pre-registered in ../protocol.md. Reuses the base_eta sweep's pinned
plan (micro_batch 31 / 1091 steps) and CRN controls verbatim; the
baseline arm is NOT rerun -- its completed record is read and compared
under the same decision rule.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.data.corpus import MemmapCorpus
from evolutionai.data.manifest import ManifestError, verify_manifest
from evolutionai.orchestration.wiring import build_base_network, build_train_loop
from evolutionai.runtime.precision import amp_dtype_for_name
from evolutionai.training.fixed_val_stream import FixedValStream
from evolutionai.training.grad_guard import NaNGuard
from evolutionai.training.losses import CrossEntropyLoss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from da_normuon import DANorMuon  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent.parent
BASELINE_JSONL = (
    EXP_DIR.parent.parent
    / "base_eta" / "2026-07-02-sweep" / "results" / "eta_0p005.jsonl"
)
DATA_DIR = Path("data")

MICRO_BATCH = 31          # base_eta pinned plan
STEPS = 1091              # base_eta pinned budget
EVAL_EVERY = 200
EXPECTED_DIGEST = "2e191c399b677d75"
SMOKE_STEPS = 30


def _baseline_summary() -> dict:
    last = None
    for line in BASELINE_JSONL.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("event") == "arm_done":
            last = event
    if last is None:
        raise RuntimeError(f"no completed baseline arm in {BASELINE_JSONL}")
    return last


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DA-NorMuon challenger arm.")
    parser.add_argument("--smoke", action="store_true", default=False)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("run_ab: CUDA is mandatory.", file=sys.stderr)
        return 3
    try:
        verify_manifest(DATA_DIR)
    except ManifestError as exc:
        print(f"run_ab: {exc}", file=sys.stderr)
        return 3
    baseline = _baseline_summary()

    spec = BASE_RUN_SPEC
    device = "cuda"
    steps = SMOKE_STEPS if args.smoke else STEPS
    results_dir = EXP_DIR / "results" / ("smoke" if args.smoke else "")
    results_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = results_dir / "da_normuon.jsonl"
    out_jsonl.unlink(missing_ok=True)

    # -- CRN-identical build (same seeds as the baseline arm) -------------
    torch.manual_seed(int(spec.torch_seed))
    net = build_base_network(spec).to(device)
    if int(net.num_params) != int(spec.expected_param_count):
        print("run_ab: param-count drift, refusing.", file=sys.stderr)
        return 4
    train_corpus = MemmapCorpus(DATA_DIR / "data.bin", vocab_size=spec.vocab_size)
    train_corpus.set_seq_len(int(spec.seq_len))
    train_corpus.batch_size = MICRO_BATCH
    dev_corpus = MemmapCorpus(DATA_DIR / "dev.bin", vocab_size=spec.vocab_size)
    dev_corpus.set_seq_len(int(spec.seq_len))
    dev_corpus.batch_size = MICRO_BATCH

    probe_rng = np.random.default_rng(0)
    first_x, _ = train_corpus.random_batch(MICRO_BATCH, probe_rng)
    first_digest = hashlib.sha256(first_x.tobytes()).hexdigest()[:16]
    if not args.smoke and first_digest != EXPECTED_DIGEST:
        print(
            f"run_ab: first-batch digest {first_digest} != expected "
            f"{EXPECTED_DIGEST}; CRN broken, arm INVALID.",
            file=sys.stderr,
        )
        return 4

    optimizer = DANorMuon(
        net.parameters(), weight_decay=float(spec.weight_decay),
    )
    loss_fn = CrossEntropyLoss()
    loop = build_train_loop(
        net=net, corpus=train_corpus, optimizer=optimizer, schedule=None,
        loss_fn=loss_fn, grad_guard=NaNGuard(), device=device,
        val_corpus=dev_corpus, eval_every=0, perf_fast=bool(spec.perf_fast),
        amp_dtype="bf16", accum_steps=1,
    )
    val_stream = FixedValStream.create(
        dev_corpus, n_batches=int(spec.val_batches),
        batch_size=int(spec.val_batch_size), seed=int(spec.val_stream_seed),
    )
    eval_autocast = amp_dtype_for_name("bf16")
    val_curve: list[tuple[int, float]] = []
    t0 = time.perf_counter()

    def _emit(event: dict) -> None:
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, sort_keys=True) + "\n")
        print(f"[da_normuon] {json.dumps(event, sort_keys=True)}", flush=True)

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
                "event": "val", "step": int(step), "val_loss": val,
                **optimizer.scale_metrics(),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
        )
        return val

    early_cadence = 10 if not args.smoke else 5

    def _on_progress(snap) -> None:
        step = int(getattr(snap, "step", 0))
        # Dense early logging: the warmup trajectory (eta_k growth) is a
        # protocol deliverable.
        if step <= 100 and step % early_cadence == 0:
            _emit(
                {
                    "event": "scale", "step": step,
                    "loss": float(getattr(snap, "loss", float("nan"))),
                    **optimizer.scale_metrics(),
                }
            )
        if step % EVAL_EVERY == 0 and step > 0:
            _eval(step)

    _emit(
        {
            "event": "arm_start", "optimizer": "da_normuon",
            "steps": int(steps), "micro_batch": MICRO_BATCH,
            "first_batch_digest": first_digest,
            "param_count": int(net.num_params),
            "r0": optimizer._r0, "cap": optimizer._cap,
        }
    )
    seg = loop.run_segment(steps=int(steps), on_progress=_on_progress)
    final_val = (
        _eval(int(steps))
        if (not val_curve or val_curve[-1][0] != steps)
        else val_curve[-1][1]
    )
    first_val = val_curve[0][1] if val_curve else float("nan")
    steps_used = int(getattr(seg, "steps_used", steps))
    valid = (
        math.isfinite(final_val)
        and final_val <= first_val
        and steps_used == int(steps)
        and (args.smoke or first_digest == EXPECTED_DIGEST)
    )
    summary = {
        "event": "arm_done", "optimizer": "da_normuon",
        "steps": int(steps), "steps_used": steps_used,
        "closing_train_loss": float(seg.closing_loss),
        "first_val": float(first_val), "final_val": float(final_val),
        "valid": bool(valid), "first_batch_digest": first_digest,
        **optimizer.scale_metrics(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    _emit(summary)

    if args.smoke:
        return 0

    # -- pre-registered verdict vs the completed baseline ------------------
    base_val = float(baseline["final_val"])
    verdict: str
    if not valid:
        verdict = "challenger_invalid"
        winner = "sf_normuon_0.005"
    else:
        rel = (base_val - final_val) / max(base_val, 1e-12)
        if abs(base_val - final_val) / max(base_val, 1e-12) < 0.002:
            verdict, winner = "tie_incumbent_stays", "sf_normuon_0.005"
        elif final_val < base_val:
            verdict, winner = "challenger_wins", "da_normuon"
        else:
            verdict, winner = "baseline_wins", "sf_normuon_0.005"
    payload = {
        "winner": winner,
        "verdict": verdict,
        "baseline_final_val": base_val,
        "challenger_final_val": float(final_val),
        "challenger_valid": bool(valid),
        "baseline": baseline,
        "challenger": summary,
        "tie_rule": "within 0.2% relative -> incumbent stays",
    }
    (results_dir / "verdict.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8",
    )
    print(json.dumps({"event": "verdict", "winner": winner,
                      "verdict": verdict,
                      "baseline_final_val": base_val,
                      "challenger_final_val": float(final_val)},
                     sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
