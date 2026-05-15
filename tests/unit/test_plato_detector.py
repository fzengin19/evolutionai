"""Tests for the plato detector (Faz 6/7)."""
from __future__ import annotations

from dataclasses import replace

import pytest

from mind.config import SIGNALS
from mind.signals.monitors import detect_plato


def _history(step_loss_pairs: list[tuple[int, float]]) -> list[dict]:
    """Convert (step, val_loss) tuples to the EngineProgress.history shape."""
    return [{"step": s, "loss": vl + 0.1, "val_loss": vl, "lr": 1e-4}
            for s, vl in step_loss_pairs]


# ---------------------------------------------------------------------------
# Guard conditions
# ---------------------------------------------------------------------------


def test_does_not_fire_during_warmup():
    sig = detect_plato([], current_step=100, scheduler_phase="stable")
    assert not sig.fired
    assert "warmup" in sig.reason


def test_does_not_fire_in_decay_phase():
    hist = _history([(i, 5.0) for i in range(1500, 2500, 100)])
    sig = detect_plato(hist, current_step=2500, scheduler_phase="decay")
    assert not sig.fired
    assert "scheduler phase" in sig.reason


def test_does_not_fire_in_rearm_window():
    hist = _history([(i, 5.0) for i in range(1500, 2500, 100)])
    sig = detect_plato(
        hist, current_step=2500, scheduler_phase="stable",
        last_tournament_step=2400,
    )
    assert not sig.fired
    assert "rearm" in sig.reason


def test_does_not_fire_without_enough_history():
    sig = detect_plato([], current_step=5000, scheduler_phase="stable")
    assert not sig.fired
    assert "not enough" in sig.reason


# ---------------------------------------------------------------------------
# Detection — synthetic loss curves
# ---------------------------------------------------------------------------


def test_flat_loss_fires_plato():
    # 1000 steps of completely flat val_loss → slope ~0 > -threshold → plato
    hist = _history([(i, 5.0) for i in range(2000, 3000, 100)])
    sig = detect_plato(hist, current_step=3000, scheduler_phase="stable")
    assert sig.fired, sig.reason
    assert abs(sig.slope_per_100) < 0.01


def test_fast_improvement_does_not_fire():
    # val_loss drops 0.5 nat per 100 steps → slope = -0.5 < -threshold → no plato
    hist = _history([(i, 5.0 - (i - 2000) * 0.005) for i in range(2000, 3000, 100)])
    sig = detect_plato(hist, current_step=3000, scheduler_phase="stable")
    assert not sig.fired
    assert "improving" in sig.reason


def test_slow_drift_below_threshold_fires():
    # Slope = -0.001 nat/100step (less than 0.005 threshold) → still plato
    hist = _history([(i, 5.0 - (i - 2000) * 0.00001) for i in range(2000, 3000, 100)])
    sig = detect_plato(hist, current_step=3000, scheduler_phase="stable")
    assert sig.fired, sig.reason


def test_noisy_around_a_plato_still_fires():
    # Mean slope near zero with random noise.
    import random
    rng = random.Random(0)
    hist = _history([(i, 5.0 + rng.uniform(-0.05, 0.05)) for i in range(2000, 3000, 100)])
    sig = detect_plato(hist, current_step=3000, scheduler_phase="stable")
    assert sig.fired, sig.reason


def test_old_history_outside_window_ignored():
    # Long-ago strong-improvement points should not save us from current plato.
    old = _history([(i, 9.0 - (i - 100) * 0.05) for i in range(100, 1000, 100)])
    recent = _history([(i, 5.0) for i in range(4000, 5000, 100)])
    sig = detect_plato(old + recent, current_step=5000, scheduler_phase="stable")
    assert sig.fired


def test_filters_non_finite_val_loss():
    # NaN val_loss rows must be skipped; remaining 0 pts → "not enough"
    hist = [{"step": i, "loss": 5.0, "val_loss": float("nan"), "lr": 1e-4}
            for i in range(2000, 3000, 100)]
    sig = detect_plato(hist, current_step=3000, scheduler_phase="stable")
    assert not sig.fired


def test_threshold_override_changes_verdict():
    """Loosening the slope threshold turns a 'still improving' into a plato."""
    # Slow steady improvement; raw slope ~ -0.001 nat/100step (after EMA ~ -0.0005)
    hist = _history([(i, 5.0 - (i - 2000) * 0.00001) for i in range(2000, 3000, 100)])
    # With the DEFAULT threshold (0.005): EMA slope -0.0005 > -0.005 → fires
    sig = detect_plato(hist, current_step=3000, scheduler_phase="stable")
    assert sig.fired
    # Tightening the threshold to 0.0001 → -0.0005 < -0.0001 → no longer plato
    tight = replace(SIGNALS, plato_slope_threshold_nat_per_100_steps=0.0001)
    sig2 = detect_plato(hist, current_step=3000, scheduler_phase="stable", cfg=tight)
    assert not sig2.fired
