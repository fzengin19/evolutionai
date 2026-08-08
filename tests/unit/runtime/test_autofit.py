"""Fix-2: central VRAM auto-fit helper."""

from __future__ import annotations

import pytest

from evolutionai.core.types.records import BatchPlan
from evolutionai.runtime.autofit import (
    _largest_fitting_micro_batch,
    fit_batch_plan,
)


@pytest.mark.unit
def test_binary_search_picks_largest_fitting() -> None:
    """Monotone probe (fits iff mb <= 20) -> largest in [1, 64] is 20."""
    got = _largest_fitting_micro_batch(lambda mb: mb <= 20, low=1, high=64)
    assert got == 20


@pytest.mark.unit
def test_binary_search_none_when_nothing_fits() -> None:
    got = _largest_fitting_micro_batch(lambda mb: False, low=1, high=64)
    assert got is None


@pytest.mark.unit
def test_binary_search_respects_floor() -> None:
    got = _largest_fitting_micro_batch(lambda mb: mb <= 100, low=8, high=16)
    assert got == 16


@pytest.mark.unit
def test_fit_batch_plan_cpu_returns_min_plan() -> None:
    """On CPU (no probing) a min_micro_batch plan is returned, valid."""
    plan = fit_batch_plan(
        net=object(),
        target_vram_gb=13.5,
        seq_len=128,
        device="cpu",
        loss_step_fn=lambda *a: None,  # CPU path returns before using it
        min_micro_batch=2,
    )
    assert isinstance(plan, BatchPlan)
    assert plan.micro_batch == 2
    assert plan.seq_len == 128
    assert plan.effective_tokens == plan.micro_batch * plan.accum_steps * plan.seq_len


@pytest.mark.unit
def test_fit_batch_plan_cpu_honours_target_tokens() -> None:
    """An explicit token budget is preserved via accum on the CPU path."""
    plan = fit_batch_plan(
        net=object(),
        target_vram_gb=13.5,
        seq_len=4,
        device="cpu",
        loss_step_fn=lambda *a: None,  # CPU path returns before using it
        min_micro_batch=2,
        target_tokens=64,
    )
    assert plan.target_tokens_per_step == 64
    assert plan.micro_batch == 2
    # accum must cover the budget: 2 * accum * 4 >= 64 -> accum >= 8
    assert plan.accum_steps == 8
    assert plan.effective_tokens == 64
