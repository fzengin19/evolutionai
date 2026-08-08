"""LR-fusion harness -- top-level orchestrator.

``run_lr_fusion_harness`` composes the four Stage 1
primitives (swept-LR baseline, CRN-paired comparison,
generic trajectory recorder, local verdict dataclass)
into a single end-to-end run:

  1. Sweep ``lr_grid`` for arm A; pick the lr that
     produced the lowest terminal loss (arm A's
     best_lr).
  2. Sweep ``lr_grid`` for arm B; pick arm B's best_lr.
  3. CRN-paired run of A and B at their respective
     best-LRs; record per-step trajectories; build
     the K-paired delta array.
  4. Bootstrap the delta array via
     ``ab_harness.statistics.paired_bootstrap_ci``;
     forward mean + CI bounds + trajectories +
     baselines into an ``LrFusionVerdict``.

The orchestrator is the only public entry point of
the ``experiments.lr_fusion`` package; everything
else is private machinery (driven by tests or by a
later campaign operator).

The harness is mechanical: it emits a verdict --
it does NOT decide a winner. The decision (which
arm, at which lr, against which equivalence margin)
is the campaign operator's job. Stage 1 is honest
plumbing; Stage 2 (next task) is the campaign-grade
verdict pipeline that consumes this verdict.
"""

from __future__ import annotations

from evolutionai.core.interfaces.optimizer import OptimizerFactory
from experiments.lr_fusion.baselines import (
    DEFAULT_LR_GRID,
    run_swept_lr,
)
from experiments.lr_fusion.paired_comparison import (
    DEFAULT_ALPHA,
    DEFAULT_BOOTSTRAP_N,
    run_paired_crn,
)
from experiments.lr_fusion.verdict import LrFusionVerdict


def run_lr_fusion_harness(
    *,
    factory_a: OptimizerFactory,
    arm_a_name: str,
    factory_b: OptimizerFactory,
    arm_b_name: str,
    lr_grid: tuple[float, ...] = DEFAULT_LR_GRID,
    n_steps: int = 20,
    seed: int = 0,
    vocab_size: int = 64,
    max_seq_len: int = 8,
    batch_size: int = 4,
    bootstrap_n: int = DEFAULT_BOOTSTRAP_N,
    alpha: float = DEFAULT_ALPHA,
) -> LrFusionVerdict:
    """End-to-end Stage 1 harness.

    Runs the swept-LR baseline per arm, picks each
    arm's best-LR, runs the CRN-paired comparison at
    those best-LRs, and bundles the per-arm baselines +
    trajectories + paired-CI into an
    ``LrFusionVerdict``.
    """
    # ---- 1) swept-LR baseline per arm ----
    baseline_a = run_swept_lr(
        factory=factory_a,
        arm_name=str(arm_a_name),
        lr_grid=tuple(lr_grid),
        n_steps=int(n_steps),
        seed=int(seed),
        vocab_size=int(vocab_size),
        max_seq_len=int(max_seq_len),
        batch_size=int(batch_size),
    )
    baseline_b = run_swept_lr(
        factory=factory_b,
        arm_name=str(arm_b_name),
        lr_grid=tuple(lr_grid),
        n_steps=int(n_steps),
        seed=int(seed),
        vocab_size=int(vocab_size),
        max_seq_len=int(max_seq_len),
        batch_size=int(batch_size),
    )
    # ---- 2) CRN-paired comparison at each arm's best-LR ----
    losses_a, losses_b, deltas, ci_record, rec_a, rec_b = run_paired_crn(
        factory_a=factory_a,
        lr_a=float(baseline_a.best_lr),
        factory_b=factory_b,
        lr_b=float(baseline_b.best_lr),
        n_steps=int(n_steps),
        seed=int(seed),
        vocab_size=int(vocab_size),
        max_seq_len=int(max_seq_len),
        batch_size=int(batch_size),
        bootstrap_n=int(bootstrap_n),
        alpha=float(alpha),
    )
    return LrFusionVerdict(
        arm_a_name=str(arm_a_name),
        arm_b_name=str(arm_b_name),
        arm_a_baseline=baseline_a,
        arm_b_baseline=baseline_b,
        arm_a_trajectory=rec_a.to_trajectory(),
        arm_b_trajectory=rec_b.to_trajectory(),
        paired_deltas=tuple(float(d) for d in deltas),
        paired_mean_delta=float(ci_record.mean_delta),
        paired_ci_low=float(ci_record.ci_low),
        paired_ci_high=float(ci_record.ci_high),
        n_steps=int(n_steps),
        metadata={
            "bootstrap_n": int(bootstrap_n),
            "alpha": float(alpha),
            "lr_grid": tuple(float(x) for x in lr_grid),
        },
    )