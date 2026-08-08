#!/usr/bin/env python3
"""Generic scaled-base trainer -- MANUAL LAUNCH ONLY, GPU. ONE numeric `scale` dial.

Trains the base for ANY numeric scale by resolving it, building + counting the real
arch, and INJECTING that spec (with expected_param_count = the MEASURED built count, so
train_base's strict num_params == expected guard passes by construction) into the frozen
base launcher's already-present `spec` seam:

    ~/.venvs/evolutionai-mamba/bin/python \
        experiments/growth_surrogate/2026-07-06-probe-discrimination/code/train_scaled_base.py --scale 5

This adds NO knob to production: `scripts/train_base.main(argv, *, spec=...)` already
accepts an injected spec, so the experiment lane varies the arch WITHOUT touching the
frozen dim448 BASE_RUN_SPEC or train_base.py. Optimizer, data manifest, saturation
rule, and byte-exact resume are inherited unchanged.

Learning rate is OVERRIDDEN per scale by `scale_profile.compute_lr_for`: each scale
has a measured anchor (scale 10: 0.01 at mb 128 from the eta-sweep winner;
scale 1: 0.005 at mb 768 from this experiment's Stage B result), and the formula
`lr * sqrt(tokens_per_step) = const` rescales the anchor to whatever batch
geometry the spec carries. The frozen BASE_RUN_SPEC.lr = 0.01 is NOT used here
for non-reference scales -- see scale_profile._ANCHOR_LR for the full table.

Output: runs/base/scale_<id>/checkpoints/ (e.g. runs/base/scale_5/checkpoints). Resume
is automatic: re-run the same command. The reference (scale == 10) is REFUSED here -- it
is the frozen 57M reference under runs/base/main and must never be retrained by this
generic path.

Known note (not a blocker): micro_batch/accum are inherited from the frozen base spec; a
smaller model has more VRAM headroom, so an operator MAY raise micro_batch on the
returned spec -- a deliberate experiment override, not a production knob. When mb/accum
changes, the LR is auto-rescaled by the rule above so the operator does not need to
re-derive it by hand.
"""
from __future__ import annotations

import os

# Must precede the FIRST torch import (mirrors train_base).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import dataclasses as dc  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scale_profile as SPR  # noqa: E402
from scale_profile import compute_lr_for  # noqa: E402


def scaled_spec(scale):
    """The resolved profile's arch as a BaseRunSpec, with expected_param_count set to the
    MEASURED built count (exact by construction).

    For scales with a measured anchor (1, 10), batch geometry AND lr come from
    scale_profile._ANCHOR_LR; for non-anchor scales they inherit from the
    frozen base spec and only lr is rescaled via the proportional rule.
    """
    import scale_planner as SP  # lazy: pulls the base builder
    profile = SPR.resolve_scale(scale)
    base_spec = SP._base_spec_for(profile)
    budget = SPR.training_budget_for(profile)
    anchor = SPR.anchor_for_scale(profile.scale)
    if anchor is not None:
        anchor_lr, mb, accum, seq_len = anchor
        mb = int(mb)
        accum = int(accum)
        seq_len = int(seq_len)
    else:
        anchor_lr = base_spec.lr
        mb = int(base_spec.micro_batch)
        accum = int(base_spec.accum_steps)
        seq_len = int(base_spec.seq_len)
    scaled_lr = compute_lr_for(
        profile.scale,
        micro_batch=mb,
        accum_steps=accum,
        seq_len=seq_len,
    )
    spec = dc.replace(
        base_spec,
        target_tokens=None,
        min_tokens_before_freeze=budget.min_tokens_before_freeze,
        saturation_window_tokens=budget.saturation_window_tokens,
        micro_batch=mb,
        accum_steps=accum,
        seq_len=seq_len,
        lr=scaled_lr,
    )
    return profile, spec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train a scaled base (MANUAL, GPU).")
    ap.add_argument("--scale", type=float, required=True,
                    help="positive numeric scale (e.g. 1, 5, 2.5). scale == 10 is the "
                         "frozen reference and is REFUSED here.")
    ap.add_argument("--run-dir", default=None,
                    help="override the run dir; defaults to runs/base/scale_<id>.")
    args = ap.parse_args(argv)

    if SPR.is_reference(args.scale):
        print("REFUSED: scale == 10 is the frozen 57M reference. This generic path "
              "must never retrain it. Use the fingerprinted reference asset instead.")
        return 2

    profile, spec = scaled_spec(args.scale)
    run_dir = args.run_dir or f"runs/base/{profile.scale_path_id}"
    print(f"# scale {profile.scale} [{profile.validation_status}] -> {run_dir}")
    print(f"# arch dim{spec.dim} L{spec.n_layers} heads{spec.n_heads} rank{spec.factorized_emb_rank} "
          f"-> expected_param_count={spec.expected_param_count:,} (measured built count)")
    print(f"# lr={spec.lr} (anchor + sqrt(tokens_per_step) scaling from scale_profile._ANCHOR_LR)")
    print(f"# base token budget target=unbounded "
          f"min_before_saturation={spec.min_tokens_before_freeze:,} "
          f"window={spec.saturation_window_tokens:,}")

    from scripts.train_base import main as train_base_main
    return train_base_main(["--run-dir", run_dir], spec=spec)


if __name__ == "__main__":
    raise SystemExit(main())
