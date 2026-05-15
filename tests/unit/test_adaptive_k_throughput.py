"""Tests for adaptive probe sizing + throughput budget (Faz 5)."""
from __future__ import annotations

import pytest

from mind.evolution.adaptive_k import decide_probe_steps
from mind.evolution.throughput import ThroughputLedger


# ---------------------------------------------------------------------------
# adaptive_k
# ---------------------------------------------------------------------------


def test_adaptive_k_no_history_holds():
    out = decide_probe_steps([], current_probe_steps=300)
    assert out.next_probe_steps == 300
    assert "no history" in out.rationale


def test_adaptive_k_high_spread_shrinks():
    # Strong signal across last 5 tournaments → shrink.
    out = decide_probe_steps([1.5, 1.6, 1.4, 1.7, 1.5], current_probe_steps=300)
    assert out.next_probe_steps == int(300 * 0.8)


def test_adaptive_k_low_spread_grows():
    out = decide_probe_steps([0.1, 0.2, 0.15, 0.1, 0.1], current_probe_steps=300)
    assert out.next_probe_steps == int(300 * 1.25)


def test_adaptive_k_band_holds():
    out = decide_probe_steps([0.6, 0.65, 0.55, 0.6, 0.6], current_probe_steps=300)
    assert out.next_probe_steps == 300


def test_adaptive_k_respects_floor():
    out = decide_probe_steps([2.0] * 5, current_probe_steps=40, min_steps=30)
    assert out.next_probe_steps >= 30


def test_adaptive_k_respects_ceiling():
    out = decide_probe_steps([0.0] * 5, current_probe_steps=500, max_steps=600)
    assert out.next_probe_steps <= 600


def test_adaptive_k_uses_only_last_five():
    # 10 high-spread then 5 low → recent low average should grow probe.
    seq = [1.5] * 10 + [0.05] * 5
    out = decide_probe_steps(seq, current_probe_steps=200)
    assert out.next_probe_steps > 200


# ---------------------------------------------------------------------------
# throughput
# ---------------------------------------------------------------------------


def test_throughput_empty_fraction_zero():
    led = ThroughputLedger()
    assert led.tournament_fraction() == 0.0
    assert not led.is_over_budget()


def test_throughput_records_and_totals():
    led = ThroughputLedger()
    led.record("steady", 100.0)
    led.record("tournament", 30.0)
    led.record("steady", 50.0)
    assert led.total() == 180.0
    assert led.total("steady") == 150.0
    assert led.total("tournament") == 30.0


def test_throughput_fraction_correct():
    led = ThroughputLedger()
    led.record("steady", 75.0)
    led.record("tournament", 25.0)
    assert led.tournament_fraction() == pytest.approx(0.25)


def test_throughput_over_budget_detected():
    led = ThroughputLedger(target_tournament_fraction=0.20)
    led.record("steady", 50.0)
    led.record("tournament", 50.0)
    assert led.is_over_budget()


def test_throughput_under_budget_owes_zero():
    led = ThroughputLedger(target_tournament_fraction=0.25)
    led.record("steady", 1000.0)
    led.record("tournament", 10.0)
    assert led.steady_time_owed_sec() == 0.0


def test_throughput_over_budget_computes_owed_steady():
    led = ThroughputLedger(target_tournament_fraction=0.25)
    led.record("steady", 50.0)
    led.record("tournament", 50.0)
    # Need fraction = 0.25 → total = 50/0.25 = 200 → owed steady = 200 - 50 - 50 = 100
    assert led.steady_time_owed_sec() == pytest.approx(100.0)


def test_throughput_negative_duration_raises():
    led = ThroughputLedger()
    with pytest.raises(ValueError):
        led.record("steady", -1.0)
