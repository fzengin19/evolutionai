#!/usr/bin/env python3
"""DF-NorMuon: one-seed beta diagnostic -> full arm -> verdict.

Pre-registered in ../protocol.md. Mirrors the DA experiment's controls
verbatim (same pinned plan, CRN digest, decision rule, baseline).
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
from df_normuon import DFNorMuon  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent.parent
BASELINE_JSONL = (
    EXP_DIR.parent.parent
    / "base_eta" / "2026-07-02-sweep" / "results" / "eta_0p005.jsonl"
)
DATA_DIR = Path("data")

MICRO_BATCH = 31
STEPS = 1091
EVAL_EVERY = 200
EXPECTED_DIGEST = "2e191c399b677d75"
BETAS = (0.02, 0.05, 0.1)
DIAG_STEPS = 100


def _baseline_summary() -> dict:
    last = None
    for line in BASELINE_JSONL.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("event") == "arm_done":
            last = event
    if last is None:
        raise RuntimeError("no completed baseline arm")
    return last


def _fresh(spec, device: str):
    torch.manual_seed(int(spec.torch_seed))
    net = build_base_network(spec).to(device)
    train_corpus = MemmapCorpus(DATA_DIR / "data.bin", vocab_size=spec.vocab_size)
    train_corpus.set_seq_len(int(spec.seq_len))
    train_corpus.batch_size = MICRO_BATCH
    dev_corpus = MemmapCorpus(DATA_DIR / "dev.bin", vocab_size=spec.vocab_size)
    dev_corpus.set_seq_len(int(spec.seq_len))
    dev_corpus.batch_size = MICRO_BATCH
    return net, train_corpus, dev_corpus


def _release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run(beta: float, steps: int, out_jsonl: Path, spec, device: str) -> dict:
    net, train_corpus, dev_corpus = _fresh(spec, device)
    probe_rng = np.random.default_rng(0)
    first_x, _ = train_corpus.random_batch(MICRO_BATCH, probe_rng)
    first_digest = hashlib.sha256(first_x.tobytes()).hexdigest()[:16]

    optimizer = DFNorMuon(
        net.parameters(), beta=float(beta),
        weight_decay=float(spec.weight_decay),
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
    out_jsonl.unlink(missing_ok=True)
    losses: list[float] = []
    val_curve: list[tuple[int, float]] = []
    t0 = time.perf_counter()

    def _emit(event: dict) -> None:
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, sort_keys=True) + "\n")
        print(f"[df beta={beta}] {json.dumps(event, sort_keys=True)}", flush=True)

    def _eval(step: int) -> float:
        val = float(
            val_stream.evaluate(
                net, loss_fn=loss_fn, device=device,
                autocast_dtype=eval_autocast, perf_fast=bool(spec.perf_fast),
            )
        )
        val_curve.append((step, val))
        _emit({"event": "val", "step": int(step), "val_loss": val,
               **optimizer.scale_metrics(),
               "elapsed_s": round(time.perf_counter() - t0, 1)})
        return val

    def _on_progress(snap) -> None:
        step = int(getattr(snap, "step", 0))
        loss = float(getattr(snap, "loss", float("nan")))
        losses.append(loss)
        if step <= 100 and step % 10 == 0:
            _emit({"event": "scale", "step": step, "loss": loss,
                   **optimizer.scale_metrics()})
        if step % EVAL_EVERY == 0 and step > 0 and steps > DIAG_STEPS:
            _eval(step)

    _emit({"event": "arm_start", "optimizer": "df_normuon",
           "beta": float(beta), "steps": int(steps),
           "micro_batch": MICRO_BATCH, "first_batch_digest": first_digest,
           "param_count": int(net.num_params)})
    seg = loop.run_segment(steps=int(steps), on_progress=_on_progress)
    final_val = None
    first_val = None
    if steps > DIAG_STEPS:
        final_val = (
            _eval(int(steps))
            if (not val_curve or val_curve[-1][0] != steps)
            else val_curve[-1][1]
        )
        first_val = val_curve[0][1] if val_curve else float("nan")
    finite = [v for v in losses if math.isfinite(v) and v > 0.0]
    steps_used = int(getattr(seg, "steps_used", steps))
    n_bad = sum(1 for v in losses if not math.isfinite(v) or v == 0.0)
    summary = {
        "event": "arm_done", "optimizer": "df_normuon", "beta": float(beta),
        "steps": int(steps), "steps_used": steps_used,
        "n_bad_steps": int(n_bad),
        "last_finite_loss": (finite[-1] if finite else None),
        "first_val": first_val, "final_val": final_val,
        "first_batch_digest": first_digest,
        **optimizer.scale_metrics(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    _emit(summary)
    del loop, optimizer, net, train_corpus, dev_corpus, val_stream
    _release()
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DF-NorMuon diagnostic + arm.")
    parser.add_argument("--diag-only", action="store_true", default=False)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("run_df: CUDA is mandatory.", file=sys.stderr)
        return 3
    try:
        verify_manifest(DATA_DIR)
    except ManifestError as exc:
        print(f"run_df: {exc}", file=sys.stderr)
        return 3
    baseline = _baseline_summary()
    spec = BASE_RUN_SPEC
    device = "cuda"
    results_dir = EXP_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # -- one-seed beta diagnostic (the paper's own selection procedure) ---
    diags = []
    for beta in BETAS:
        out = results_dir / f"diag_beta_{str(beta).replace('.', 'p')}.jsonl"
        diags.append(_run(float(beta), DIAG_STEPS, out, spec, device))
    healthy = [
        d for d in diags
        if d["n_bad_steps"] == 0 and d["last_finite_loss"] is not None
    ]
    if not healthy:
        print("run_df: every beta diverged in diagnostic; not viable.",
              file=sys.stderr)
        (results_dir / "beta_choice.json").write_text(
            json.dumps({"chosen": None, "diags": diags}, indent=2,
                       sort_keys=True), encoding="utf-8",
        )
        return 4
    chosen = min(healthy, key=lambda d: d["last_finite_loss"])["beta"]
    (results_dir / "beta_choice.json").write_text(
        json.dumps({"chosen": chosen, "diags": diags}, indent=2,
                   sort_keys=True), encoding="utf-8",
    )
    print(json.dumps({"event": "beta_chosen", "beta": chosen}, sort_keys=True),
          flush=True)
    if args.diag_only:
        return 0

    # -- full arm on the chosen beta ---------------------------------------
    summary = _run(
        float(chosen), STEPS, results_dir / "df_normuon.jsonl", spec, device,
    )
    final_val = summary["final_val"]
    valid = (
        final_val is not None and math.isfinite(final_val)
        and final_val <= summary["first_val"]
        and summary["steps_used"] == STEPS
        and summary["n_bad_steps"] == 0
        and summary["first_batch_digest"] == EXPECTED_DIGEST
    )
    base_val = float(baseline["final_val"])
    if not valid:
        verdict, winner = "challenger_invalid", "sf_normuon_0.005"
    elif abs(base_val - final_val) / max(base_val, 1e-12) < 0.002:
        verdict, winner = "tie_incumbent_stays", "sf_normuon_0.005"
    elif final_val < base_val:
        verdict, winner = "challenger_wins", "df_normuon"
    else:
        verdict, winner = "baseline_wins", "sf_normuon_0.005"
    payload = {
        "winner": winner, "verdict": verdict,
        "baseline_final_val": base_val,
        "challenger_final_val": final_val,
        "challenger_valid": bool(valid),
        "beta": chosen, "baseline": baseline, "challenger": summary,
        "tie_rule": "within 0.2% relative -> incumbent stays",
    }
    (results_dir / "verdict.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8",
    )
    print(json.dumps({"event": "verdict", "winner": winner,
                      "verdict": verdict, "baseline_final_val": base_val,
                      "challenger_final_val": final_val}, sort_keys=True),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
