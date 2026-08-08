from __future__ import annotations

from importlib import import_module
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st


def _try_import(module_path: str, attr: str) -> Any:
    try:
        module = import_module(module_path)
        return getattr(module, attr)
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"{module_path}.{attr} not yet implemented: {exc}")


def _sky_ladder_factory() -> Any:
    return _try_import("evolutionai.training.schedule.skyladder", "SkyLadder")


def _wsd_factory() -> Any:
    return _try_import("evolutionai.training.schedule.wsd", "Wsd")


@st.composite
def _sky_ladder_config(draw: Any) -> Any:
    base_lr = draw(st.floats(min_value=0.01, max_value=1.0, allow_nan=False, allow_infinity=False))
    total_steps = draw(st.integers(min_value=20, max_value=200))
    warmup = draw(st.integers(min_value=1, max_value=max(1, total_steps // 3)))
    cooldown_start = draw(st.integers(min_value=warmup + 1, max_value=total_steps - 1))
    return base_lr, warmup, cooldown_start, total_steps


@st.composite
def _wsd_config(draw: Any) -> Any:
    max_lr = draw(st.floats(min_value=0.01, max_value=1.0, allow_nan=False, allow_infinity=False))
    total_steps = draw(st.integers(min_value=20, max_value=200))
    warmup = draw(st.integers(min_value=1, max_value=max(1, total_steps // 3)))
    plateau_end = draw(st.integers(min_value=warmup + 1, max_value=total_steps - 1))
    return max_lr, warmup, plateau_end, total_steps


@pytest.mark.properties
@settings(max_examples=30, deadline=None)
@given(cfg=_sky_ladder_config())
def test_sky_ladder_warmup_is_monotonic_non_decreasing(cfg: Any) -> None:
    base_lr, warmup, cooldown_start, total_steps = cfg
    schedule = _sky_ladder_factory()(
        base_lr=base_lr, warmup=warmup, cooldown_start=cooldown_start, total_steps=total_steps
    )

    prev = schedule.lr_at(0)
    for step in range(1, warmup + 1):
        current = schedule.lr_at(step)
        assert current >= prev - 1e-9, (
            f"warmup must be non-decreasing at step={step}: prev={prev} current={current}"
        )
        prev = current


@pytest.mark.properties
@settings(max_examples=30, deadline=None)
@given(cfg=_sky_ladder_config())
def test_sky_ladder_cooldown_is_monotonic_non_increasing(cfg: Any) -> None:
    base_lr, warmup, cooldown_start, total_steps = cfg
    schedule = _sky_ladder_factory()(
        base_lr=base_lr, warmup=warmup, cooldown_start=cooldown_start, total_steps=total_steps
    )

    prev = schedule.lr_at(cooldown_start)
    for step in range(cooldown_start + 1, total_steps + 1):
        current = schedule.lr_at(step)
        assert current <= prev + 1e-9, (
            f"cooldown must be non-increasing at step={step}: prev={prev} current={current}"
        )
        prev = current


@pytest.mark.properties
@settings(max_examples=30, deadline=None)
@given(cfg=_wsd_config(), step=st.integers(min_value=0, max_value=500))
def test_wsd_lr_at_is_bounded_by_max_lr(cfg: Any, step: int) -> None:
    max_lr, warmup, plateau_end, total_steps = cfg
    schedule = _wsd_factory()(
        max_lr=max_lr, warmup=warmup, plateau_end=plateau_end, total_steps=total_steps
    )

    value = schedule.lr_at(step)
    assert value >= 0.0, f"lr_at must be non-negative, got {value}"
    assert value <= max_lr + 1e-9, f"lr_at must be bounded above by max_lr={max_lr}, got {value}"
