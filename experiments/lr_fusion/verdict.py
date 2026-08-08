"""LR-fusion harness -- local verdict dataclass (no evolutionai import).

The ``LrFusionVerdict`` lives HERE (not in
``evolutionai.core.types``) for the same reason
``MaterialGateDecision`` lives in
``experiments.ab_harness.statistics``: the harness
emits a private vocabulary that the production codebase
does not own. Promoting a verdict dataclass into
``evolutionai.core.types`` would couple the production
codebase to the experiment lane; the
``experiments_forbidden`` import-linter contract is the
right way around this -- the experiment owns its own
types and may import from ``evolutionai``, but the
production codebase never reaches back.

The architectural invariant is enforced by
``tests/unit/experiments/lr_fusion/test_import_discipline.py``
which parses this file and asserts no ``evolutionai``
imports appear in the source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SweptBaselineRow:
    """One row of the swept-LR baseline table.

    Attributes:
        lr: the learning rate that was tried (the harness
            does NOT hardcode any lr -- the campaign
            operator supplies the grid).
        loss: the terminal training loss for this lr
            (mean over the last ``--tail`` segments,
            forwarded by the harness).
    """

    lr: float
    loss: float


@dataclass(frozen=True)
class SweptBaseline:
    """The full swept-LR table for one arm.

    ``best_lr`` is the lr that produced the lowest
    ``loss`` in ``rows``; ``best_loss`` is that loss
    value. The pair is the baseline the harness uses
    when paired-comparing the two arms (the
    paired-comparison always drives each arm at its
    best-LR; a comparison at a non-best lr would
    conflate optimizer quality with lr choice).
    """

    arm_name: str
    rows: tuple[SweptBaselineRow, ...]
    best_lr: float
    best_loss: float


@dataclass(frozen=True)
class TrajectoryPoint:
    """One per-step capture from the trajectory logger.

    Attributes:
        step_idx: zero-indexed step number.
        loss: the loss observed at this step.
        per_group: a dict keyed by ``param_groups`` index
            whose value is a dict of the numeric attr names
            observed on that group (typically ``{"lr": ...,
            "weight_decay": ...}`` but the recorder is
            GENERIC -- it introspects whatever numeric
            scalar the optimizer exposes; a future
            schedule-free / parameter-free optimizer's
            ``auto_lr`` / ``d`` coefficient lands in this
            dict without a harness change).
    """

    step_idx: int
    loss: float
    per_group: tuple[dict[str, float], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class LrFusionVerdict:
    """The Stage 1 verdict dataclass (mirrors ``ab_harness``
    ``Verdict`` shape but local to this experiment).

    Attributes:
        arm_a_name / arm_b_name: human-readable labels for
            the two arms (e.g. ``"NorMuon"`` /
            ``"AdamW"``).
        arm_a_baseline / arm_b_baseline: the per-arm
            swept-LR baselines (each carries its own
            ``best_lr`` / ``best_loss``).
        arm_a_trajectory / arm_b_trajectory: per-step
            (loss + per-group attrs) trajectories recorded
            at the per-arm best-LR.
        paired_deltas: per-step loss delta array
            ``loss_a_step_i - loss_b_step_i`` (length
            ``n_steps``). The paired-bootstrap CI is built
            from this array; the harness never collapses
            to a single delta.
        paired_mean_delta: mean of ``paired_deltas``
            (forwarded from the bootstrap).
        paired_ci_low / paired_ci_high: percentile
            bootstrap CI bounds (forwarded from the
            bootstrap).
        n_steps: the K step count the paired run
            executed (the bootstrap's ``n_samples``).
    """

    arm_a_name: str
    arm_b_name: str
    arm_a_baseline: SweptBaseline
    arm_b_baseline: SweptBaseline
    arm_a_trajectory: tuple[TrajectoryPoint, ...]
    arm_b_trajectory: tuple[TrajectoryPoint, ...]
    paired_deltas: tuple[float, ...]
    paired_mean_delta: float
    paired_ci_low: float
    paired_ci_high: float
    n_steps: int
    metadata: dict[str, Any] = field(default_factory=dict)