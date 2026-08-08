#!/usr/bin/env python3
"""Per-step eta diagnostics for the first ~100 steps (user request).

Question under test: how much does sf_normuon's per-matrix scaling
(`eta_hat = 0.2 * eta * sqrt(m*n) / ||P_hat||_F`) actually vary across
matrices ("regions"), and can it compensate a too-large base eta? Also:
where exactly does eta=0.02 blow up?

Method: an INSTRUMENTED SUBCLASS of the production optimizer (allowed:
experiments subclass/inject, never monkey-patch). `step()` first calls
the production step unchanged, then RE-COMPUTES each 2D matrix's
eta_hat from the post-step state (same m and v the step used, same
Newton-Schulz), so the recorded numbers are exactly what the step
applied -- behaviour is byte-identical to production.

Output: results/diag_eta_<v>.jsonl, one line per step with the train
loss and the eta_hat spread (min / median / max over all 2D matrices)
plus the per-element RMS step size.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import math
import sys
import time
from pathlib import Path

import torch

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.data.manifest import ManifestError, verify_manifest
from evolutionai.orchestration.wiring import build_base_network, build_train_loop
from evolutionai.training.grad_guard import NaNGuard
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer._ns_iter import expand_rows, newton_schulz
from evolutionai.training.optimizer.sf_normuon import _SFNorMuonImpl

EXP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path("data")

ETAS = (0.005, 0.02)
STEPS = 100
MICRO_BATCH = 31  # the sweep's pinned plan (results/plan.json)


class _InstrumentedSFNorMuon(_SFNorMuonImpl):
    """Production step + post-hoc per-matrix eta_hat recording."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.step_metrics: list[dict] = []

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        out = super().step(closure)
        eta_hats: list[float] = []
        rms_steps: list[float] = []
        for group in self.param_groups:
            eta = float(group["lr"])
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            for p in group["params"]:
                if p.grad is None or p.ndim != 2:
                    continue
                state = self.state[p]
                if "m" not in state or "v" not in state:
                    continue
                # Same m and v the production step just used -> the
                # recomputed eta_hat is exactly the applied one.
                P_t = newton_schulz(state["m"], steps=ns_steps)
                v_broadcast = expand_rows(state["v"], P_t.size(0))
                P_hat = P_t / (torch.sqrt(v_broadcast) + eps)
                p_hat_norm = float(torch.linalg.norm(P_hat)) + 1e-12
                fan_out, fan_in = p.shape
                eta_hat = 0.2 * eta * (float(fan_out * fan_in) ** 0.5) / p_hat_norm
                # Per-element RMS of the applied update
                # ||eta_hat * P_hat||_F / sqrt(m*n) -- by construction
                # this collapses to ~0.2 * eta for every matrix.
                rms = eta_hat * p_hat_norm / (float(fan_out * fan_in) ** 0.5)
                eta_hats.append(eta_hat)
                rms_steps.append(rms)
        eta_hats.sort()
        rms_steps.sort()

        def _q(vals: list[float], frac: float) -> float | None:
            return vals[int(frac * (len(vals) - 1))] if vals else None

        self.step_metrics.append(
            {
                "eta_hat_min": _q(eta_hats, 0.0),
                "eta_hat_med": _q(eta_hats, 0.5),
                "eta_hat_max": _q(eta_hats, 1.0),
                "rms_step_min": _q(rms_steps, 0.0),
                "rms_step_med": _q(rms_steps, 0.5),
                "rms_step_max": _q(rms_steps, 1.0),
                "n_matrices": len(eta_hats),
            }
        )
        return out


def _run_diag(eta: float, out_path: Path) -> None:
    spec = BASE_RUN_SPEC
    device = "cuda"
    torch.manual_seed(int(spec.torch_seed))
    net = build_base_network(spec).to(device)

    from evolutionai.data.corpus import MemmapCorpus

    train_corpus = MemmapCorpus(DATA_DIR / "data.bin", vocab_size=spec.vocab_size)
    train_corpus.set_seq_len(int(spec.seq_len))
    train_corpus.batch_size = MICRO_BATCH
    dev_corpus = MemmapCorpus(DATA_DIR / "dev.bin", vocab_size=spec.vocab_size)
    dev_corpus.set_seq_len(int(spec.seq_len))
    dev_corpus.batch_size = MICRO_BATCH

    optimizer = _InstrumentedSFNorMuon(
        net.parameters(), lr=float(eta),
        weight_decay=float(spec.weight_decay),
    )
    loop = build_train_loop(
        net=net, corpus=train_corpus, optimizer=optimizer, schedule=None,
        loss_fn=CrossEntropyLoss(), grad_guard=NaNGuard(), device=device,
        val_corpus=dev_corpus, eval_every=0, perf_fast=bool(spec.perf_fast),
        amp_dtype="bf16", accum_steps=1,
    )
    out_path.unlink(missing_ok=True)
    losses: list[float] = []
    t0 = time.perf_counter()

    def _on_progress(snap) -> None:
        step = int(getattr(snap, "step", 0))
        loss = float(getattr(snap, "loss", float("nan")))
        losses.append(loss)
        metrics = (
            optimizer.step_metrics[-1]
            if optimizer.step_metrics else {}
        )
        row = {
            "step": step,
            "loss": loss,
            "eta": float(eta),
            **metrics,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        if step <= 10 or step % 10 == 0 or not math.isfinite(loss):
            print(f"[diag eta={eta}] {json.dumps(row, sort_keys=True)}", flush=True)

    loop.run_segment(steps=STEPS, on_progress=_on_progress)
    finite = [v for v in losses if math.isfinite(v)]
    first_bad = next(
        (i + 1 for i, v in enumerate(losses) if not math.isfinite(v)), None,
    )
    print(
        json.dumps(
            {
                "event": "diag_done",
                "eta": float(eta),
                "steps_finite": len(finite),
                "first_nonfinite_step": first_bad,
                "last_finite_loss": finite[-1] if finite else None,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    del loop, optimizer, net, train_corpus, dev_corpus
    import gc

    gc.collect()
    torch.cuda.empty_cache()


def main() -> int:
    if not torch.cuda.is_available():
        print("diagnose_eta: CUDA is mandatory.", file=sys.stderr)
        return 3
    try:
        verify_manifest(DATA_DIR)
    except ManifestError as exc:
        print(f"diagnose_eta: {exc}", file=sys.stderr)
        return 3
    results = EXP_DIR / "results"
    results.mkdir(parents=True, exist_ok=True)
    for eta in ETAS:
        _run_diag(float(eta), results / f"diag_eta_{str(eta).replace('.', 'p')}.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
