"""WSDSchedule unit tests — base curve, damping, phase transitions."""
from __future__ import annotations

import math

import pytest

from mind.training.scheduler import WSDSchedule, apply_lr


# ---------- Default shape ----------

def test_default_decay_is_15_percent():
    """decay_steps=0 → 15% of total_steps."""
    s = WSDSchedule(peak_lr=3e-4, total_steps=50_000, warmup_steps=1500)
    assert s.decay_steps == 7_500


def test_default_min_lr_is_nonzero():
    """min_lr default is 1e-5 (not 0) so cosine doesn't zero out micro-tuning."""
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=100)
    assert s.min_lr == 1e-5


def test_default_damping_params():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=100)
    assert s.post_commit_damp_window == 100
    assert s.post_commit_damp_factor == 0.85


# ---------- Base lr_at ----------

def test_warmup_is_linear_from_zero_to_peak():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=1000, decay_steps=1)
    # step 0 → 3e-4 × 1/1000 = 3e-7
    assert s.lr_at(0) == pytest.approx(3e-7)
    # step 499 → 3e-4 × 500/1000 = 1.5e-4
    assert s.lr_at(499) == pytest.approx(1.5e-4)
    # step 999 → 3e-4 × 1000/1000 = 3e-4 (peak)
    assert s.lr_at(999) == pytest.approx(3e-4)


def test_stable_phase_holds_peak_lr():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=500, decay_steps=1000)
    # Anywhere in stable [500, 9000) → peak.
    for step in (500, 2500, 5000, 8999):
        assert s.lr_at(step) == pytest.approx(3e-4)


def test_decay_cosine_lands_at_min_lr():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=500, decay_steps=1000, min_lr=1e-5)
    # First decay step ≈ peak.
    assert s.lr_at(9000) == pytest.approx(3e-4, rel=1e-3)
    # Last step → min_lr.
    assert s.lr_at(9999) == pytest.approx(1e-5)


def test_phase_at_boundaries():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=500, decay_steps=1000)
    assert s.phase_at(0) == "warmup"
    assert s.phase_at(499) == "warmup"
    assert s.phase_at(500) == "stable"
    assert s.phase_at(8999) == "stable"
    assert s.phase_at(9000) == "decay"
    assert s.phase_at(9999) == "decay"


# ---------- Validation ----------

def test_warmup_plus_decay_exceeds_total_raises():
    with pytest.raises(ValueError, match="warmup .* decay .* must be"):
        WSDSchedule(peak_lr=3e-4, total_steps=100, warmup_steps=60, decay_steps=60)


def test_negative_warmup_raises():
    with pytest.raises(ValueError, match="warmup_steps must be"):
        WSDSchedule(peak_lr=3e-4, total_steps=100, warmup_steps=-1)


def test_damp_factor_out_of_range_raises():
    with pytest.raises(ValueError, match="post_commit_damp_factor"):
        WSDSchedule(peak_lr=3e-4, total_steps=100, warmup_steps=10,
                    post_commit_damp_factor=1.5)
    with pytest.raises(ValueError, match="post_commit_damp_factor"):
        WSDSchedule(peak_lr=3e-4, total_steps=100, warmup_steps=10,
                    post_commit_damp_factor=0.0)


def test_damp_window_negative_raises():
    with pytest.raises(ValueError, match="post_commit_damp_window"):
        WSDSchedule(peak_lr=3e-4, total_steps=100, warmup_steps=10,
                    post_commit_damp_window=-5)


# ---------- Damping ----------

def test_damping_factor_at_commit_step_is_factor():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=100,
                    post_commit_damp_window=100, post_commit_damp_factor=0.85)
    assert s.damping_factor(0) == pytest.approx(0.85)


def test_damping_factor_at_window_is_one():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=100,
                    post_commit_damp_window=100, post_commit_damp_factor=0.85)
    assert s.damping_factor(100) == pytest.approx(1.0)
    # And beyond.
    assert s.damping_factor(150) == pytest.approx(1.0)
    assert s.damping_factor(10_000) == pytest.approx(1.0)


def test_damping_factor_linear_midpoint():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=100,
                    post_commit_damp_window=100, post_commit_damp_factor=0.85)
    # At step 50 (halfway), factor halfway: 0.85 + 0.5 × 0.15 = 0.925
    assert s.damping_factor(50) == pytest.approx(0.925)


def test_damping_window_zero_is_disabled():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=100,
                    post_commit_damp_window=0)
    assert s.damping_factor(0) == 1.0
    assert s.damping_factor(50) == 1.0


def test_damping_factor_negative_steps_since_commit_is_one():
    """Defensive: future commit step (should never happen, but be safe)."""
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=100)
    assert s.damping_factor(-1) == 1.0


def test_lr_at_with_damping_no_commit_equals_base():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=500,
                    decay_steps=1000)
    for step in (0, 250, 5000, 9500):
        assert s.lr_at_with_damping(step, None) == s.lr_at(step)


def test_lr_at_with_damping_inside_window_reduces_lr():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=500,
                    decay_steps=1000, post_commit_damp_window=100,
                    post_commit_damp_factor=0.85)
    # Commit at step 5000, current step 5000 → lr × 0.85
    assert s.lr_at_with_damping(5000, 5000) == pytest.approx(3e-4 * 0.85)
    # Step 5050 → lr × 0.925
    assert s.lr_at_with_damping(5050, 5000) == pytest.approx(3e-4 * 0.925)


def test_lr_at_with_damping_outside_window_equals_base():
    s = WSDSchedule(peak_lr=3e-4, total_steps=10_000, warmup_steps=500,
                    decay_steps=1000, post_commit_damp_window=100,
                    post_commit_damp_factor=0.85)
    # Commit at step 5000, current step 5100 → window expired
    assert s.lr_at_with_damping(5100, 5000) == s.lr_at(5100)


# ---------- apply_lr ----------

class _FakeOptim:
    def __init__(self, n_groups: int = 2) -> None:
        self.param_groups = [{"lr": 0.0} for _ in range(n_groups)]


def test_apply_lr_sets_every_group():
    opt = _FakeOptim(n_groups=3)
    apply_lr(opt, 1.5e-4)
    for g in opt.param_groups:
        assert g["lr"] == 1.5e-4
