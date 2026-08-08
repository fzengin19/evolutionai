"""Unit tests for :class:`evolutionai.runtime.watchdog.SlownessWatchdog`.

The watchdog is the layer-1 detector behind the
``watchdog_warning`` telemetry channel. It is a pure rolling-baseline
comparator: it observes ``elapsed_ms`` and ``peak_vram_mb`` and
returns a :class:`WatchdogDecision` describing whether either signal
crossed its configured threshold. These tests pin the public contract
without touching the train loop or any concrete model.
"""

from __future__ import annotations

import pytest
from evolutionai.runtime.watchdog import (
    SlownessWatchdog,
    WatchdogDecision,
)


@pytest.mark.unit
def test_watchdog_decision_is_frozen() -> None:
    """Decisions are frozen dataclasses; mutating them must raise."""
    decision = WatchdogDecision(kind="ok")
    with pytest.raises(Exception):
        decision.kind = "slowness"  # type: ignore[misc]


@pytest.mark.unit
def test_watchdog_does_not_fire_below_min_samples() -> None:
    """Before ``min_samples`` observations the watchdog stays quiet.

    The first few steps are dominated by cuBLAS / cudnn init noise;
    a threshold breach during warmup must not surface as a warning.
    """
    watchdog = SlownessWatchdog(window=5, elapsed_ratio=0.1, min_samples=3)

    # Each observation is far above the previous, but the rolling
    # mean has fewer than ``min_samples`` entries so the decision
    # stays ``"ok"``.
    assert watchdog.observe(elapsed_ms=100.0, peak_vram_mb=1.0).kind == "ok"
    assert watchdog.observe(elapsed_ms=100.0, peak_vram_mb=1.0).kind == "ok"
    decision = watchdog.observe(elapsed_ms=100.0, peak_vram_mb=1.0)
    assert decision.kind == "ok"
    assert not decision.tripped


@pytest.mark.unit
def test_watchdog_fires_slowness_on_real_spike() -> None:
    """A 10x slowdown vs the rolling mean trips the slowness signal."""
    watchdog = SlownessWatchdog(window=5, elapsed_ratio=0.5, min_samples=3)

    for ms in (10.0, 10.0, 10.0):
        watchdog.observe(elapsed_ms=ms, peak_vram_mb=0.0)

    decision = watchdog.observe(elapsed_ms=200.0, peak_vram_mb=0.0)
    assert decision.tripped
    assert decision.slowness
    assert not decision.vram
    assert decision.kind == "slowness"
    assert decision.elapsed_ratio > 0.5
    assert decision.elapsed_baseline_ms == pytest.approx(10.0, abs=1e-6)


@pytest.mark.unit
def test_watchdog_fires_vram_on_real_growth() -> None:
    """A 5x VRAM growth vs the rolling mean trips the VRAM signal."""
    watchdog = SlownessWatchdog(window=5, vram_ratio=0.3, min_samples=3)

    for mb in (10.0, 10.0, 10.0):
        watchdog.observe(elapsed_ms=1.0, peak_vram_mb=mb)

    decision = watchdog.observe(elapsed_ms=1.0, peak_vram_mb=100.0)
    assert decision.tripped
    assert decision.vram
    assert not decision.slowness
    assert decision.kind == "vram"
    assert decision.vram_ratio > 0.3


@pytest.mark.unit
def test_watchdog_kind_both_when_both_signals_trip() -> None:
    """When both signals breach, ``kind`` is ``"both"`` (slowness + vram)."""
    watchdog = SlownessWatchdog(
        window=5, elapsed_ratio=0.5, vram_ratio=0.3, min_samples=3
    )

    for _ in range(3):
        watchdog.observe(elapsed_ms=10.0, peak_vram_mb=10.0)

    decision = watchdog.observe(elapsed_ms=200.0, peak_vram_mb=100.0)
    assert decision.kind == "both"
    assert decision.slowness
    assert decision.vram


@pytest.mark.unit
def test_watchdog_rolling_window_drops_oldest() -> None:
    """The window bounds the rolling buffer; oldest entries are dropped."""
    watchdog = SlownessWatchdog(window=3, elapsed_ratio=0.5, min_samples=3)

    for ms in (100.0, 100.0, 100.0):
        watchdog.observe(elapsed_ms=ms, peak_vram_mb=0.0)
    for ms in (100.0, 100.0, 100.0):
        watchdog.observe(elapsed_ms=ms, peak_vram_mb=0.0)

    # The rolling buffer is bounded to 3 entries -> mean is still 100.
    # A 10% bump (110.0) is well inside the 50% threshold.
    decision = watchdog.observe(elapsed_ms=110.0, peak_vram_mb=0.0)
    assert decision.kind == "ok"
    assert decision.elapsed_baseline_ms == pytest.approx(100.0, abs=1e-6)
    # A 2x sample still trips the threshold under window=3 / 50%.
    spiked = watchdog.observe(elapsed_ms=500.0, peak_vram_mb=0.0)
    assert spiked.tripped
    assert spiked.slowness


@pytest.mark.unit
def test_watchdog_rejects_invalid_construction() -> None:
    """Construction validates parameters with descriptive ValueErrors."""
    with pytest.raises(ValueError, match="window must be positive"):
        SlownessWatchdog(window=0)
    with pytest.raises(ValueError, match="elapsed_ratio must be non-negative"):
        SlownessWatchdog(elapsed_ratio=-0.1)
    with pytest.raises(ValueError, match="vram_ratio must be non-negative"):
        SlownessWatchdog(vram_ratio=-0.1)
    with pytest.raises(ValueError, match="min_samples must be >= 1"):
        SlownessWatchdog(min_samples=0)


@pytest.mark.unit
def test_watchdog_zero_baseline_is_treated_as_no_regression() -> None:
    """When the baseline is zero, ratios are undefined and stay ``ok``."""
    watchdog = SlownessWatchdog(window=4, elapsed_ratio=0.1, min_samples=3)
    # Three zero-baseline observations.
    for _ in range(3):
        watchdog.observe(elapsed_ms=0.0, peak_vram_mb=0.0)
    # A non-zero sample cannot be compared against a zero mean -> ok.
    decision = watchdog.observe(elapsed_ms=5.0, peak_vram_mb=5.0)
    assert decision.kind == "ok"
    assert decision.elapsed_ratio == 0.0
    assert decision.vram_ratio == 0.0


@pytest.mark.unit
def test_watchdog_step_counter_advances_per_observe() -> None:
    """``decision.step`` reflects the 1-indexed observation count."""
    watchdog = SlownessWatchdog(window=5, min_samples=3)
    for expected in range(1, 6):
        decision = watchdog.observe(elapsed_ms=1.0, peak_vram_mb=1.0)
        assert decision.step == expected


@pytest.mark.unit
def test_watchdog_reset_clears_history() -> None:
    """``reset()`` returns the watchdog to the pre-observation state."""
    watchdog = SlownessWatchdog(window=4, elapsed_ratio=0.1, min_samples=2)
    for _ in range(5):
        watchdog.observe(elapsed_ms=1.0, peak_vram_mb=1.0)
    watchdog.reset()
    # After reset, the first two observations are below ``min_samples`` again.
    assert watchdog.observe(elapsed_ms=1.0, peak_vram_mb=1.0).step == 1
    assert watchdog.observe(elapsed_ms=1.0, peak_vram_mb=1.0).step == 2