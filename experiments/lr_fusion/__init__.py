"""LR-fusion experiment -- Stage 1 (harness infrastructure only).

This package hosts the harness that compares two optimizer
process-knobs (the existing ``NormuonFactory`` and
``AdamWFactory`` for the Stage 1 demonstration). The
harness is the audit trail for a future campaign -- a
later task supplies the precise math spec for a
schedule-free / parameter-free / per-region-scale
optimizer, and the campaign operator drives the harness
end-to-end on the production corpus.

The package mirrors ``experiments/ab_harness``'s structural
discipline: every public dataclass that the experiment
emits lives here (NOT in ``evolutionai.core.types``); the
pure statistics come from ``experiments.ab_harness.statistics``
(we do NOT reimplement ``paired_bootstrap_ci`` -- the
``tests/unit/experiments/ab_harness`` invariant guards that
file's purity).

Architecture contract:
  - ``experiments/lr_fusion`` MAY import from
    ``evolutionai`` (we need the real factory, the real
    network, the real ``OptimizerFactory`` ABC).
  - ``evolutionai`` MUST NEVER import from
    ``experiments/lr_fusion`` -- enforced by the
    ``experiments_forbidden`` import-linter contract.

Stage 1 scope (this package):
  1. ``baselines.py`` -- swept-LR baseline runner (no
     hardcoded learning rates; an honest grid).
  2. ``paired_comparison.py`` -- CRN-paired arm run +
     ``paired_bootstrap_ci`` on the per-step loss delta.
  3. ``trajectory.py`` -- per-step (loss, per-param-group
     scalar attrs) recorder hook. GENERIC: a future
     schedule-free optimizer's auto-LR trajectory is
     captured without harness changes (the recorder
     introspects ``optimizer.param_groups[i]`` dict, not
     a hardcoded schema).
  4. ``verdict.py`` -- ``LrFusionVerdict`` dataclass
     (local; no ``evolutionai`` import).
  5. ``driver.py`` -- orchestration that composes 1+4
     + 2+3 into a single verdict.

Caveat (mechanical-done, NOT a quality claim): Stage 1
proves the harness runs end-to-end on the production
defaults (NorMuon + AdamW) and produces CRN-deterministic
verdicts. The campaign question -- "is the new
optimizer X better than AdamW/NorMuon on the real
corpus" -- is left to the next task, which supplies the
new optimizer's math spec.
"""

from __future__ import annotations

from experiments.lr_fusion.baselines import (
    DEFAULT_LR_GRID,
    run_swept_lr,
)
from experiments.lr_fusion.driver import run_lr_fusion_harness
from experiments.lr_fusion.paired_comparison import (
    DEFAULT_ALPHA,
    DEFAULT_BOOTSTRAP_N,
    run_paired_crn,
)
from experiments.lr_fusion.trajectory import (
    TrajectoryRecorder,
    build_factory_optimizer,
)
from experiments.lr_fusion.verdict import (
    LrFusionVerdict,
    SweptBaseline,
    SweptBaselineRow,
    TrajectoryPoint,
)


__all__ = [
    # driver
    "run_lr_fusion_harness",
    # baselines
    "run_swept_lr",
    "DEFAULT_LR_GRID",
    # paired comparison
    "run_paired_crn",
    "DEFAULT_BOOTSTRAP_N",
    "DEFAULT_ALPHA",
    # trajectory
    "TrajectoryRecorder",
    "build_factory_optimizer",
    # verdict
    "LrFusionVerdict",
    "SweptBaseline",
    "SweptBaselineRow",
    "TrajectoryPoint",
]