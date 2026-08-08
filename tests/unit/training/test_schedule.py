from __future__ import annotations

import pytest
from evolutionai.core.interfaces.schedule import LRSchedule
from evolutionai.core.types.records import ScheduleKind


def test_lr_schedule_abc_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        LRSchedule()


def test_lr_schedule_subclass_missing_methods_cannot_instantiate() -> None:
    class _BrokenSchedule(LRSchedule):
        pass

    with pytest.raises(TypeError):
        _BrokenSchedule()


def test_sky_ladder_is_lr_schedule_subclass(sky_ladder_cls) -> None:
    assert issubclass(sky_ladder_cls, LRSchedule)


def test_sky_ladder_warmup_is_linear_ramp(sky_ladder_cls) -> None:
    schedule = sky_ladder_cls(base_lr=1.0, warmup=10, cooldown_start=90, total_steps=100)
    assert schedule.lr_at(0) == pytest.approx(0.0)
    assert schedule.lr_at(5) == pytest.approx(0.5)
    assert schedule.lr_at(10) == pytest.approx(1.0)


def test_sky_ladder_plateau_holds_base_lr(sky_ladder_cls) -> None:
    schedule = sky_ladder_cls(base_lr=1.0, warmup=10, cooldown_start=90, total_steps=100)
    for step in (10, 50, 89):
        assert schedule.lr_at(step) == pytest.approx(1.0), (
            f"plateau must hold base_lr at step={step}"
        )


def test_sky_ladder_cooldown_is_linear_decay_to_zero(sky_ladder_cls) -> None:
    schedule = sky_ladder_cls(base_lr=1.0, warmup=10, cooldown_start=90, total_steps=100)
    assert schedule.lr_at(90) == pytest.approx(1.0)
    assert schedule.lr_at(95) == pytest.approx(0.5)
    assert schedule.lr_at(100) == pytest.approx(0.0)


def test_sky_ladder_warmup_is_monotonic_non_decreasing(sky_ladder_cls) -> None:
    schedule = sky_ladder_cls(base_lr=1.0, warmup=20, cooldown_start=80, total_steps=100)
    prev = schedule.lr_at(0)
    for step in range(1, 21):
        current = schedule.lr_at(step)
        assert current >= prev - 1e-9, (
            f"warmup must be non-decreasing; step={step} decreased from {prev} to {current}"
        )
        prev = current


def test_sky_ladder_cooldown_is_monotonic_non_increasing(sky_ladder_cls) -> None:
    schedule = sky_ladder_cls(base_lr=1.0, warmup=10, cooldown_start=80, total_steps=100)
    prev = schedule.lr_at(80)
    for step in range(81, 101):
        current = schedule.lr_at(step)
        assert current <= prev + 1e-9, (
            f"cooldown must be non-increasing; step={step} increased from {prev} to {current}"
        )
        prev = current


def test_sky_ladder_group_scale_old_is_always_one(sky_ladder_cls) -> None:
    schedule = sky_ladder_cls(base_lr=1.0, warmup=10, cooldown_start=90, total_steps=100)
    for step in (0, 5, 50, 95, 100):
        assert schedule.group_scale("old", step) == 1.0


def test_sky_ladder_group_scale_new_ramps_across_warmup(sky_ladder_cls) -> None:
    schedule = sky_ladder_cls(base_lr=1.0, warmup=10, cooldown_start=90, total_steps=100)
    assert schedule.group_scale("new", 0) == pytest.approx(0.0)
    assert schedule.group_scale("new", 5) == pytest.approx(0.5)
    assert schedule.group_scale("new", 10) == pytest.approx(1.0)
    assert schedule.group_scale("new", 50) == pytest.approx(1.0)
    assert schedule.group_scale("new", 100) == pytest.approx(1.0)


def test_wsd_is_lr_schedule_subclass(wsd_cls) -> None:
    assert issubclass(wsd_cls, LRSchedule)


def test_wsd_three_phase_curve(wsd_cls) -> None:
    schedule = wsd_cls(max_lr=1.0, warmup=10, plateau_end=80, total_steps=100)
    assert schedule.lr_at(0) == pytest.approx(0.0)
    assert schedule.lr_at(5) == pytest.approx(0.5)
    assert schedule.lr_at(10) == pytest.approx(1.0)
    for step in (10, 40, 80):
        assert schedule.lr_at(step) == pytest.approx(1.0), (
            f"plateau must hold max_lr at step={step}"
        )
    assert schedule.lr_at(90) == pytest.approx(0.5)
    assert schedule.lr_at(100) == pytest.approx(0.0)


def test_wsd_lr_at_end_of_total_steps_is_zero(wsd_cls) -> None:
    schedule = wsd_cls(max_lr=0.5, warmup=5, plateau_end=50, total_steps=100)
    assert schedule.lr_at(100) == pytest.approx(0.0, abs=1e-6)


def test_schedule_dispatch_routes_skyladder_kind(schedule_dispatch_cls) -> None:
    from evolutionai.training.schedule.skyladder import SkyLadder

    schedule = schedule_dispatch_cls().build(ScheduleKind.SKYLADDER)
    assert isinstance(schedule, SkyLadder)


def test_schedule_dispatch_routes_wsd_kind(schedule_dispatch_cls) -> None:
    from evolutionai.training.schedule.wsd import Wsd

    schedule = schedule_dispatch_cls().build(ScheduleKind.WSD)
    assert isinstance(schedule, Wsd)
