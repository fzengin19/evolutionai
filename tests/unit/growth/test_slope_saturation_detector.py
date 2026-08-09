"""Unit tests for ``SlopeSaturationDetector`` (Phase 10b).

Caveat (10b-mechanical-done): these tests pin the FIRING RULE
(EMA slope < threshold + ``lr_stable`` + ``min_history``) on
known-shape val-loss curves. They do NOT pin whether the rule
actually distinguishes "genuine saturation" from "LR artefact"
-- that is a CAMPAIGN-only question (the 10d hook wires a real
effective-LR probe; this file tests the detector's MECHANIC).

The "is the rule the right one" question is left to the
campaign operator. The detector's contract is
``should_grow(history) -> bool``; the 10b unit tests check
that the contract fires on the documented rule's expected
shape.
"""

from __future__ import annotations

import pytest

from evolutionai.growth.saturation_detector import (
    NeverGrowSaturationDetector,
    SlopeSaturationDetector,
)


def test_fires_on_plateau_after_enough_history() -> None:
    """A flat val-loss sequence fires the detector once
    ``min_history`` is reached and the slope is below the
    threshold.
    """
    det = SlopeSaturationDetector(
        min_history=3, window=3, slope_threshold=1e-3,
    )
    assert det.should_grow(history=[1.0, 1.0, 1.0]) is True


def test_skips_when_history_too_short() -> None:
    """The detector does not fire until at least ``min_history``
    entries have been recorded.
    """
    det = SlopeSaturationDetector(
        min_history=5, window=5, slope_threshold=1e-3,
    )
    assert det.should_grow(history=[]) is False
    assert det.should_grow(history=[1.0]) is False
    assert det.should_grow(history=[1.0, 1.0]) is False
    assert det.should_grow(history=[1.0, 1.0, 1.0, 1.0]) is False
    assert det.should_grow(history=[1.0, 1.0, 1.0, 1.0, 1.0]) is True


def test_skips_when_still_falling() -> None:
    """A monotonically-decreasing val-loss sequence does NOT fire:
    the slope is large and negative, exceeding the (small)
    threshold.
    """
    det = SlopeSaturationDetector(
        min_history=3, window=3, slope_threshold=1e-3,
    )
    # Big downward steps => slope is large in magnitude.
    assert det.should_grow(history=[1.0, 0.5, 0.0]) is False


def test_crn_deterministic_same_input_same_verdict() -> None:
    """Two detectors with the same knobs and the same input
    produce the same verdict. CRN invariant: same seed + same
    data -> same result. (The slope detector is deterministic
    for a given input; no internal RNG is sampled.)
    """
    det1 = SlopeSaturationDetector(
        min_history=3, window=3, slope_threshold=1e-3,
    )
    det2 = SlopeSaturationDetector(
        min_history=3, window=3, slope_threshold=1e-3,
    )
    history = [1.0, 1.0, 1.0, 0.5, 0.5, 0.5]
    assert det1.should_grow(history=history) == det2.should_grow(
        history=history,
    )


def test_skips_when_lr_stable_returns_false() -> None:
    """The deferred ``lr_stable`` hook lets the detector refuse
    to fire on a flat slope when the LR is in a known-bad zone.
    The 10d hook replaces the default ``lambda: True`` with a
    real effective-LR probe.
    """
    det = SlopeSaturationDetector(
        min_history=3, window=3, slope_threshold=1e-3,
        lr_stable=lambda: False,
    )
    # Even a perfectly flat val-loss sequence does NOT fire when
    # the LR is flagged as unstable (an LR artefact would
    # produce the same shape; the deferred hook is the
    # 10d-only disambiguator).
    assert det.should_grow(history=[1.0, 1.0, 1.0]) is False


def test_validates_constructor_knobs() -> None:
    """Construction-time validation rejects out-of-range knobs."""
    with pytest.raises(ValueError):
        SlopeSaturationDetector(window=0)
    with pytest.raises(ValueError):
        SlopeSaturationDetector(ema_alpha=0.0)
    with pytest.raises(ValueError):
        SlopeSaturationDetector(ema_alpha=1.5)
    with pytest.raises(ValueError):
        SlopeSaturationDetector(slope_threshold=-0.1)
    with pytest.raises(ValueError):
        SlopeSaturationDetector(min_history=0)


def test_never_grow_detector_always_false() -> None:
    """The never-grow detector refuses to fire on every input shape.

    Empty history, a single value, a monotonic-decreasing sequence,
    and an all-``NaN`` sequence (the last is the exact shape that
    WOULD fire ``SlopeSaturationDetector`` on a flat curve) -- every
    shape returns ``False`` because this detector has no firing rule.
    """
    det = NeverGrowSaturationDetector()
    assert det.should_grow(history=[]) is False
    assert det.should_grow(history=[1.0]) is False
    assert det.should_grow(history=[5.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0]) is False
    # Flat history is exactly the pattern that WOULD fire
    # SlopeSaturationDetector -- confirm this detector still refuses.
    assert det.should_grow(history=[float("nan")] * 10) is False