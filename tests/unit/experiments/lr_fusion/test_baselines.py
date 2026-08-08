"""Swept-LR baseline runner -- real-flow tests (Stage 1).

The whole point of the harness is that the swept-LR
runner is real (not hardcoded) and CRN-deterministic
(same seed -> byte-identical loss trajectory across
two calls). These tests prove both invariants
end-to-end on the real ``MindNetwork`` + real
``NormuonFactory`` (no mocks of the optimizer).
"""

from __future__ import annotations

import pytest

from evolutionai.training.optimizer.normuon import NormuonFactory
from experiments.lr_fusion.baselines import (
    DEFAULT_LR_GRID,
    run_swept_lr,
)


@pytest.mark.unit
def test_swept_lr_runner_returns_best_lr_and_is_crn_deterministic() -> None:
    """``run_swept_lr`` with the same seed returns a
    byte-identical ``SweptBaseline`` across two calls
    (CRN-deterministic). ``best_lr`` is the lr that
    produced the lowest ``terminal loss`` in the grid.
    """
    factory = NormuonFactory()
    grid = (1e-4, 1e-3, 1e-2)
    baseline_a = run_swept_lr(
        factory, arm_name="NorMuon", lr_grid=grid,
        n_steps=5, seed=42,
    )
    baseline_b = run_swept_lr(
        factory, arm_name="NorMuon", lr_grid=grid,
        n_steps=5, seed=42,
    )
    # Byte-identical across two calls with the same seed.
    assert baseline_a.best_lr == baseline_b.best_lr
    assert baseline_a.best_loss == baseline_b.best_loss
    assert len(baseline_a.rows) == len(baseline_b.rows)
    for ra, rb in zip(baseline_a.rows, baseline_b.rows):
        assert ra.lr == rb.lr
        assert ra.loss == rb.loss
    # The baseline has one row per grid entry.
    assert len(baseline_a.rows) == len(grid)
    # best_lr is one of the grid entries.
    assert baseline_a.best_lr in grid
    # best_loss equals the row whose lr == best_lr.
    best_row = next(
        r for r in baseline_a.rows if r.lr == baseline_a.best_lr
    )
    assert best_row.loss == baseline_a.best_loss


@pytest.mark.unit
def test_swept_lr_runner_default_grid_is_wide_and_honest() -> None:
    """The default swept-LR grid is NOT tied to a
    specific optimizer (a wide honest band from 1e-4
    to 1e-2). The harness does NOT hardcode lr=0.02.
    """
    assert min(DEFAULT_LR_GRID) <= 1e-4
    assert max(DEFAULT_LR_GRID) >= 1e-2
    assert len(DEFAULT_LR_GRID) >= 5


@pytest.mark.unit
def test_swept_lr_runner_different_seeds_produce_different_losses() -> None:
    """Sanity: different seeds produce different
    trajectories (CRN does not collapse to a single
    fixed loss). The seed is the only knob here.
    """
    factory = NormuonFactory()
    grid = (1e-4, 1e-3, 1e-2)
    baseline_a = run_swept_lr(
        factory, arm_name="NorMuon", lr_grid=grid,
        n_steps=5, seed=0,
    )
    baseline_b = run_swept_lr(
        factory, arm_name="NorMuon", lr_grid=grid,
        n_steps=5, seed=1,
    )
    # At least one row's loss differs (CRN is not
    # collapsed -- different seeds => different data
    # sequences => different losses).
    diffs = [
        ra.loss != rb.loss
        for ra, rb in zip(baseline_a.rows, baseline_b.rows)
    ]
    assert any(diffs), (
        "different seeds must produce different losses "
        "(CRN seed is the only knob -- sanity that it "
        "is wired through)"
    )