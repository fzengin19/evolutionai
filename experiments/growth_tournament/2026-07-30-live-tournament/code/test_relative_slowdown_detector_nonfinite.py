from __future__ import annotations

import math

from relative_slowdown_detector import RelativeSlowdownDetector


def test_observe_health_counts_nonfinite_signals_and_segment_resets() -> None:
    detector = RelativeSlowdownDetector(smoothing=1)

    for expected in (1, 2, 3):
        detector.observe_health(history=[2.0, 1.0, math.nan])
        assert detector.latest["nonpositive_streak"] == expected

    detector.note_growth_event(history_length=2)
    assert detector.latest["nonpositive_streak"] == 0


def test_should_grow_counts_nonfinite_signals() -> None:
    detector = RelativeSlowdownDetector(smoothing=1)

    for expected in (1, 2, 3):
        assert detector.should_grow(history=[2.0, 1.0, math.nan]) is False
        assert detector.latest["nonpositive_streak"] == expected


def test_should_grow_ratio_nonfinite_branch_consistency(monkeypatch) -> None:
    """Pin the ratio guard even though earlier finite guards normally dominate it."""
    detector = RelativeSlowdownDetector(smoothing=1)
    detector._nonpositive_streak = 2
    calls = iter((True, True, False))
    monkeypatch.setattr(math, "isfinite", lambda _value: next(calls))

    assert detector.should_grow(history=[2.0, 1.0, 0.0]) is False
    assert detector.latest["nonpositive_streak"] == 3
