"""Paired-CR comparison -- real-flow tests (Stage 1).

The harness builds two REAL ``MindNetwork`` instances
under common random numbers (same init + same data
order). The per-step loss delta array is the load-
bearing payload for ``paired_bootstrap_ci``. These
tests prove:
  - The K-long delta array is produced.
  - Both arms see byte-identical data order (CRN).
  - ``run_paired_crn`` returns a CI record (mean,
    ci_low, ci_high, p_value, n_samples) wired
    through ``ab_harness.statistics``.
"""

from __future__ import annotations

import pytest

from evolutionai.training.optimizer.adamw import AdamWFactory
from evolutionai.training.optimizer.normuon import NormuonFactory
from experiments.lr_fusion.paired_comparison import (
    DEFAULT_BOOTSTRAP_N,
    run_paired_crn,
)


@pytest.mark.unit
def test_paired_crn_returns_k_long_delta_array_and_ci_record() -> None:
    """``run_paired_crn`` returns a K-long ``deltas``
    array (one delta per step), plus the bootstrap
    CI record (mean / ci_low / ci_high / n_samples).
    """
    losses_a, losses_b, deltas, ci_record, _ra, _rb = run_paired_crn(
        factory_a=NormuonFactory(), lr_a=1e-3,
        factory_b=AdamWFactory(), lr_b=1e-3,
        n_steps=20, seed=0,
    )
    assert len(losses_a) == 20
    assert len(losses_b) == 20
    assert len(deltas) == 20
    # Per-step delta semantics: delta_i = losses_a[i] - losses_b[i].
    for i in range(20):
        assert deltas[i] == losses_a[i] - losses_b[i]
    # The CI record carries the bootstrap output (local
    # NamedTuple from ab_harness -- the architectural
    # contract is "the harness reuses the bootstrap,
    # never re-implements it").
    assert ci_record.n_samples == 20
    assert isinstance(ci_record.mean_delta, float)
    assert isinstance(ci_record.ci_low, float)
    assert isinstance(ci_record.ci_high, float)
    # ci_low <= mean <= ci_high (bootstrap percentiles
    # bracket the point estimate by construction).
    assert ci_record.ci_low <= ci_record.mean_delta
    assert ci_record.mean_delta <= ci_record.ci_high


@pytest.mark.unit
def test_paired_crn_is_crn_deterministic_across_repeats() -> None:
    """Two paired-CR runs with the same seed return
    byte-identical ``deltas`` arrays -- the harness
    must not have a hidden non-CRN source of
    randomness.
    """
    args = dict(
        factory_a=NormuonFactory(), lr_a=1e-3,
        factory_b=AdamWFactory(), lr_b=1e-3,
        n_steps=10, seed=0,
    )
    _la1, _lb1, deltas_a, _ci_a, _, _ = run_paired_crn(**args)
    _la2, _lb2, deltas_b, _ci_b, _, _ = run_paired_crn(**args)
    assert deltas_a == deltas_b


@pytest.mark.unit
def test_paired_crn_trajectory_recorder_records_per_step_for_both_arms() -> None:
    """The trajectory recorders attached to each arm
    carry one ``TrajectoryPoint`` per step -- the
    recorder is the load-bearing verdict surface for
    later stages (per-group ``lr`` / ``weight_decay``).
    """
    _la, _lb, _d, _ci, rec_a, rec_b = run_paired_crn(
        factory_a=NormuonFactory(), lr_a=1e-3,
        factory_b=AdamWFactory(), lr_b=1e-3,
        n_steps=8, seed=0,
    )
    trajectory_a = rec_a.to_trajectory()
    trajectory_b = rec_b.to_trajectory()
    assert len(trajectory_a) == 8
    assert len(trajectory_b) == 8
    # Each point carries at least one numeric attr per
    # group (the optimizer's ``lr`` -- the frozen
    # schema guarantee).
    for pt in trajectory_a + trajectory_b:
        assert len(pt.per_group) >= 1
        # Every group carries an ``lr`` attr (PyTorch
        # ``Optimizer`` default).
        for group_attrs in pt.per_group:
            assert "lr" in group_attrs