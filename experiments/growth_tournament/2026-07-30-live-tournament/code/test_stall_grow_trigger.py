"""Unit tests for StallGrowTrigger (plan PLAN_STALL_GROW_TRIGGER.md rev2,
section 5.1).

The trigger is driven through the REAL ``RelativeSlowdownDetector`` as
its inner (with injected gradient closures) so the telemetry chain the
production wiring uses is exercised end-to-end, not a stub.

Sequence-construction helper: losses are appended round by round; each
``step`` call feeds the FULL history to ``should_grow`` exactly like
the engine does.
"""
from __future__ import annotations

import math
from typing import Callable

import pytest

from relative_slowdown_detector import RelativeSlowdownDetector
from stall_grow_trigger import (
    DEFAULT_NO_REF_GRACE_WINDOWS,
    StallGrowTrigger,
)


class _GradRig:
    """Controllable grad_rms / grad_cv / live-block closures."""

    def __init__(
        self,
        rms: float | None = 1e-3,
        cv: float | None = 0.3,
        live: int | None = 2,
    ) -> None:
        self.rms = rms
        self.cv = cv
        self.live = live

    def rms_fn(self) -> float | None:
        return self.rms

    def cv_fn(self) -> float | None:
        return self.cv

    def live_fn(self) -> int:
        return 0 if self.live is None else int(self.live)


def _make_trigger(rig: _GradRig, **kwargs) -> StallGrowTrigger:
    smoothing = kwargs.pop("smoothing", 2)
    inner = RelativeSlowdownDetector(
        grad_cv_fn=rig.cv_fn,
        grad_live_fn=rig.live_fn,
        smoothing=smoothing,
    )
    return StallGrowTrigger(
        inner, grad_rms_fn=rig.rms_fn, smoothing=smoothing, **kwargs
    )


class _Runner:
    """Append one loss per call; each call sees the full history."""

    def __init__(self, trigger: StallGrowTrigger) -> None:
        self._trigger = trigger
        self.losses: list[float] = []

    def step(self, loss: float) -> bool:
        self.losses.append(loss)
        return self._trigger.should_grow(history=list(self.losses))


# ---------------------------------------------------------------------------
# 1. The core rule: K=3 consecutive (stall, healthy) fires.
# ---------------------------------------------------------------------------


def test_fast_learning_waits_then_three_stall_rounds_fire():
    rig = _GradRig()
    trig = _make_trigger(rig)
    run = _Runner(trig)

    # Fast learning: every drop 0.5 -> ratio ~1.0 -> still improving.
    for loss in (10.0, 9.5, 9.0, 8.5, 8.0):
        assert run.step(loss) is False
    assert trig.latest["reason"].startswith("still improving:")

    # Decay to 10x-slower-than-peak: drops 0.04 vs reference 0.5.
    # smoothing=2 smears the fast->slow transition for one window, so
    # the third CONSECUTIVE stall window lands on the fourth step.
    results = [run.step(7.96), run.step(7.92), run.step(7.88), run.step(7.84)]
    assert results == [False, False, False, True]
    latest = trig.latest
    assert latest["fired"] is True
    assert latest["grow_streak"] >= 1
    assert "loss stalled" in latest["reason"]
    assert latest["grace_fired"] is False


def test_true_plateau_nonpositive_drop_is_the_strongest_stall_evidence():
    """THE regression test: current_drop <= 0 must FIRE, not refuse.

    The retired composite refused here forever (relative_slowdown_
    detector.py's nonpositive branch + `return fired and inner_fired`).
    """
    rig = _GradRig()
    trig = _make_trigger(rig, smoothing=1)
    run = _Runner(trig)

    for loss in (10.0, 9.5, 9.0, 8.5):  # opening drops 0.5
        run.step(loss)
    # Perfectly flat plateau: drops exactly 0.0 -> ratio 0.0 < 0.10.
    results = [run.step(8.5), run.step(8.5), run.step(8.5)]
    assert results == [False, False, True], (
        f"a true plateau with a healthy gradient must grow after K=3 "
        f"stall rounds; got {results}, latest={trig.latest}"
    )
    assert trig.latest["current_drop"] == 0.0


def test_one_and_two_stall_rounds_wait_only_the_third_fires():
    rig = _GradRig()
    trig = _make_trigger(rig, smoothing=1)
    run = _Runner(trig)
    # Reference 0.5. Improving windows keep drop >= 0.06 (ratio >= 0.12,
    # safely ABOVE the boundary); stall windows use drop 0.001
    # (ratio 0.002, safely below).
    for loss in (10.0, 9.5, 9.0, 8.5, 8.44, 8.38):
        assert run.step(loss) is False  # still improving
    # Two stall rounds then one improving round resets the streak.
    assert run.step(8.379) is False  # stall 1/3
    assert run.step(8.378) is False  # stall 2/3
    assert trig.latest["grow_streak"] == 2
    assert run.step(8.30) is False  # strong improvement resets
    assert trig.latest["grow_streak"] == 0
    assert run.step(8.299) is False  # fresh streak 1
    assert run.step(8.298) is False  # 2
    assert run.step(8.297) is True  # 3 -> fire


def test_single_stall_then_improvement_never_fires():
    """Slow windows isolated between STRONG positive-improvement windows
    never accumulate a streak (monotone loss, alternating rates)."""
    rig = _GradRig()
    trig = _make_trigger(rig, smoothing=1)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5):
        run.step(loss)
    # Alternate: tiny improvement (stall) / strong improvement (no stall).
    loss_value = 8.5
    fired_any = False
    for i in range(12):
        if i % 2 == 0:
            loss_value -= 0.001  # stall window
        else:
            loss_value -= 0.3  # strong improvement window
        if run.step(loss_value):
            fired_any = True
            break
    assert fired_any is False, (
        "isolated stall windows separated by real improvement must never "
        f"fire; latest={trig.latest}"
    )


# ---------------------------------------------------------------------------
# 2. Gradient-side blocks.
# ---------------------------------------------------------------------------


def test_healthy_loss_stall_with_dead_relative_floor_does_not_fire():
    rig = _GradRig(rms=1e-3)
    trig = _make_trigger(rig)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5):
        run.step(loss)
    # Peak seen at 1e-3 -> floor 1% * 1e-3 = 1e-5. Now the gradient
    # collapses to 1e-6: below the RELATIVE floor -> grad_ok False.
    rig.rms = 1e-6
    for _ in range(6):
        assert run.step(8.5) is False
    assert trig.latest["hold_streak"] >= 1
    assert trig.latest["grow_streak"] == 0
    assert trig.latest["grad_rms_floor_effective"] == pytest.approx(1e-5)


def test_healthy_loss_stall_with_high_cv_blocks_fire():
    rig = _GradRig(cv=0.7)  # above GRAD_CV_MAX=0.5: unbalanced
    trig = _make_trigger(rig)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5):
        run.step(loss)
    for _ in range(6):
        assert run.step(8.5) is False
    assert trig.latest["hold_streak"] >= 1
    assert trig.latest["grad_cv"] == 0.7


def test_zero_live_blocks_blocks_fire():
    rig = _GradRig(live=0)
    trig = _make_trigger(rig)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5):
        run.step(loss)
    for _ in range(6):
        assert run.step(8.5) is False
    assert trig.latest["hold_streak"] >= 1


def test_unmeasurable_gradient_counts_toward_hold_not_grow():
    rig = _GradRig(rms=None, cv=None, live=None)
    trig = _make_trigger(rig, smoothing=1)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5):
        run.step(loss)
    for _ in range(3):
        run.step(8.5)
    assert trig.latest["hold_streak"] == 3, (
        "stall + unmeasurable gradient is HOLD evidence after K rounds "
        "(conservative: a break cannot be ruled out); "
        f"latest={trig.latest}"
    )
    assert "broken run" in trig.latest["reason"]


# ---------------------------------------------------------------------------
# 3. HOLD/GROW race (plan section 4, rev2): oscillating evidence waits.
# ---------------------------------------------------------------------------


def test_oscillating_grad_health_neither_holds_nor_grows():
    """The v9 race scenario: stall persists while grad_cv alternates
    around the 0.5 threshold (measured 0.44 vs threshold margin 0.06).
    Symmetric K means NEITHER verdict may fire on mixed evidence."""
    rig = _GradRig(cv=0.44)
    trig = _make_trigger(rig)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5):
        run.step(loss)
    for i in range(10):
        rig.cv = 0.44 if i % 2 == 0 else 0.55
        assert run.step(8.5) is False, (
            f"round {i}: oscillating gradient evidence must produce no "
            f"destructive action; latest={trig.latest}"
        )
    assert trig.latest["hold_streak"] < 3
    assert trig.latest["grow_streak"] < 3


def test_hold_requires_k_consecutive_unhealthy_observations():
    rig = _GradRig(cv=0.9)
    trig = _make_trigger(rig, smoothing=1)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5):
        run.step(loss)
    assert run.step(8.5) is False
    assert trig.latest["hold_streak"] == 1
    assert run.step(8.5) is False
    assert trig.latest["hold_streak"] == 2
    assert run.step(8.5) is False
    assert trig.latest["hold_streak"] == 3
    assert "broken run" in trig.latest["reason"]
    # One healthy round resets the hold streak entirely.
    rig.cv = 0.3
    run.step(8.5)
    assert trig.latest["hold_streak"] == 0


# ---------------------------------------------------------------------------
# 4. Confirmed reference (plan section 2.3).
# ---------------------------------------------------------------------------


def test_opening_reference_seeds_confirmed_from_average():
    rig = _GradRig()
    trig = _make_trigger(rig)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5, 8.0, 7.5):
        run.step(loss)
    latest = trig.latest
    assert latest["reference_confirmed"] is True
    assert latest["reference_drop"] == pytest.approx(0.5)
    assert latest["reference_set_at_round"] is not None


def test_single_spike_never_becomes_the_reference():
    rig = _GradRig()
    trig = _make_trigger(rig)
    run = _Runner(trig)
    # Opening: drops 0.5 -> reference 0.5.
    for loss in (10.0, 9.5, 9.0, 8.5, 8.0):
        run.step(loss)
    before = trig.latest["reference_drop"]
    # One huge lucky window (+2.0 drop)...
    run.step(6.0)
    # ...followed by normal slow windows. The spike stays pending and
    # must NOT replace the confirmed reference.
    for loss in (5.996, 5.992, 5.988, 5.984):
        run.step(loss)
    latest = trig.latest
    assert latest["reference_drop"] == before, (
        f"a single spike must not inflate the confirmed reference; "
        f"latest={latest}"
    )
    # And the slow windows against the UNINFLATED reference are real
    # stalls: three of them fire (the spike must not have trivialised
    # the ratio into an instant fire either).
    assert latest["fired"] is True or latest["grow_streak"] >= 1


def test_two_consecutive_raising_windows_confirm_new_reference():
    rig = _GradRig()
    trig = _make_trigger(rig, smoothing=1)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5, 8.0):
        run.step(loss)
    assert trig.latest["reference_drop"] == pytest.approx(0.5)
    # A genuine acceleration: two consecutive 1.0-drop windows confirm.
    run.step(7.0)
    assert trig.latest["reference_drop"] == pytest.approx(0.5)
    run.step(6.0)
    assert trig.latest["reference_drop"] == pytest.approx(1.0)
    assert trig.latest["windows_since_reference"] == 0


# ---------------------------------------------------------------------------
# 5. Dead-reference grace (plan section 2.4).
# ---------------------------------------------------------------------------


def test_grace_path_counts_evaluations_then_forces_stall():
    """A docked Lego that contributes nothing: no positive reference
    appears; after NO_REF_GRACE_WINDOWS evaluated windows stall is
    forced True and a healthy gradient grows WITH the loud marker."""
    grace = 5  # shortened for the test; semantics identical
    rig = _GradRig()
    trig = _make_trigger(
        rig,
        no_ref_grace_windows=grace,
        min_windows_in_segment=2,
        smoothing=2,
    )
    run = _Runner(trig)
    # Gateless-dip opening: losses WORSEN then stay flat (negative and
    # zero drops -- no positive drop ever appears).
    losses = [10.0, 10.1, 10.1, 10.1]
    results = []
    for loss in losses:
        results.append(run.step(loss))
    for _ in range(grace):
        results.append(run.step(10.1))
    # After the grace budget the forced stall accumulates; a healthy
    # gradient then fires with the marker.
    results.append(run.step(10.1))
    results.append(run.step(10.1))
    results.append(run.step(10.1))
    assert any(results), f"grace path must eventually fire; {results}"
    assert trig.latest["fired"] is True
    assert trig.latest["grace_fired"] is True
    assert "[grace-dead-reference]" in trig.latest["reason"]
    assert trig.latest["grace_evaluations"] >= grace


def test_grace_counter_resets_on_note_growth_event():
    rig = _GradRig()
    trig = _make_trigger(rig, no_ref_grace_windows=4, smoothing=2)
    run = _Runner(trig)
    for loss in (10.0, 10.1, 10.1, 10.1, 10.1, 10.1):
        run.step(loss)
    assert trig.latest["grace_evaluations"] > 0
    trig.note_growth_event(len(run.losses))
    assert trig.latest["grace_evaluations"] == 0
    assert trig.latest["hold_streak"] == 0
    assert trig.latest["grow_streak"] == 0
    assert trig.latest["reference_confirmed"] is False


# ---------------------------------------------------------------------------
# 6. Guards and schema.
# ---------------------------------------------------------------------------


def test_min_windows_guard_reports_insufficient_drops_prefix():
    rig = _GradRig()
    trig = _make_trigger(rig, min_windows_in_segment=8, smoothing=2)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5, 8.49, 8.48):
        assert run.step(loss) is False
    assert trig.latest["reason"].startswith("only ")
    assert "need 8" in trig.latest["reason"]


def test_gate_ready_false_blocks_fire_with_gate_closed_code_reason():
    rig = _GradRig()
    trig = _make_trigger(rig)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5):
        run.step(loss)
    # Simulate the gate-aware wrapper publishing a closed gate on the
    # inner detector's telemetry (production arm A/B shape).
    inner = trig.inner
    inner.record_gate_blocked(gate_open_streak=1, gate_confirmation_windows=3)
    for _ in range(4):
        assert run.step(8.5) is False
    assert trig.latest["gate_ready"] is False
    assert trig.latest["reason"] == "newest Lego gate is not terminally open"


def test_latest_schema_carries_legacy_plus_audit_fields():
    rig = _GradRig()
    trig = _make_trigger(rig)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5, 8.49, 8.48, 8.47):
        run.step(loss)
    latest = trig.latest
    legacy_keys = {
        "fired", "reason", "reference_drop", "current_drop", "ratio",
        "grad_cv", "grad_live_blocks", "nonpositive_streak",
        "gate_ready", "gate_open_streak", "gate_confirmation_windows",
        "gate_diagnostics",
    }
    audit_keys = {
        "grow_streak", "hold_streak", "grad_rms",
        "grad_rms_floor_effective", "grad_rms_segment_peak",
        "reference_set_at_round", "windows_since_reference",
        "reference_confirmed", "grace_evaluations", "grace_fired",
    }
    missing = (legacy_keys | audit_keys) - set(latest)
    assert not missing, f"latest schema is missing keys: {missing}"


def test_inner_detector_still_advances_every_call():
    rig = _GradRig()
    trig = _make_trigger(rig)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5, 8.45):
        run.step(loss)
    inner_latest = trig.natural.latest
    assert inner_latest["current_drop"] is not None, (
        "the inner detector's telemetry stream must keep advancing even "
        "though its verdict is ignored"
    )


def test_note_growth_event_forwards_to_inner():
    rig = _GradRig()
    trig = _make_trigger(rig)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5, 8.45, 8.40):
        run.step(loss)
    assert trig.natural.latest["nonpositive_streak"] is not None
    trig.note_growth_event(len(run.losses))
    assert trig.natural.latest["reference_drop"] is None
    assert trig.natural.latest["ratio"] is None


def test_constructor_validation_rejects_bad_constants():
    rig = _GradRig()
    inner = RelativeSlowdownDetector(smoothing=2)
    with pytest.raises(ValueError):
        StallGrowTrigger(inner, grad_rms_fn=rig.rms_fn, stall_k=0)
    with pytest.raises(ValueError):
        StallGrowTrigger(inner, grad_rms_fn=rig.rms_fn, stall_ratio=0.0)
    with pytest.raises(ValueError):
        StallGrowTrigger(
            inner, grad_rms_fn=rig.rms_fn, grad_rms_rel_floor_ratio=1.5
        )


def test_relative_floor_tracks_segment_peak_updates():
    rig = _GradRig(rms=1e-4)
    trig = _make_trigger(rig)
    run = _Runner(trig)
    for loss in (10.0, 9.5, 9.0, 8.5):
        run.step(loss)
    assert trig.latest["grad_rms_segment_peak"] == pytest.approx(1e-4)
    assert trig.latest["grad_rms_floor_effective"] == pytest.approx(1e-6)
    # Gradient strength doubles mid-segment: both the peak reading and
    # the effective floor follow within the same round.
    rig.rms = 2e-4
    run.step(8.49)
    assert trig.latest["grad_rms_segment_peak"] == pytest.approx(2e-4)
    assert trig.latest["grad_rms_floor_effective"] == pytest.approx(2e-6)
