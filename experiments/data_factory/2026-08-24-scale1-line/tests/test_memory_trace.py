"""Four moments, and the one subtraction that catches a leaking probe.

Protocol section 6.4. The probe-level peak was already split into parameters,
optimizer state and the activation residual -- that says what the memory was
made of. It does not say WHEN it was held, and it cannot say whether the
probe gave it back.

The fourth point is why this family exists. A probe that leaks corrupts every
event after it, slowly and invisibly: the next candidate starts higher and
looks more expensive than it is, and every number derived from its cost is
biased by an amount nothing in the row records.
"""
from __future__ import annotations

import pytest

from scale1_line.cost_model import (
    MEMORY_TRACE_POINTS,
    memory_trace,
    memory_trace_point,
)
from scale1_line.integrity import IntegrityReport, _validate_candidate_row
from scale1_line.row_contract import MeasurementStatus


def _points(*, before=1_000, after_dock=1_500, peak=5_000, after_restore=1_000):
    return [
        memory_trace_point("before_dock", {"allocated_bytes": before}),
        memory_trace_point("after_dock", {"allocated_bytes": after_dock}),
        memory_trace_point("peak", {"allocated_bytes": peak}),
        memory_trace_point("after_restore", {"allocated_bytes": after_restore}),
    ]


def test_a_clean_probe_gives_the_memory_back():
    trace = memory_trace(_points())
    assert trace["leak_bytes"] == 0
    assert trace["leaked"] is False


def test_a_probe_that_keeps_bytes_is_caught_and_says_how_many():
    trace = memory_trace(_points(after_restore=1_000 + 4_096))
    assert trace["leak_bytes"] == 4_096
    assert trace["leaked"] is True


def test_an_unmeasurable_end_makes_the_leak_unmeasurable_not_zero():
    """Zero is the answer that means "no leak". A missing reading must not be
    able to produce it -- that would make a broken reader look like a clean
    probe, which is the most expensive possible confusion here."""
    points = _points()
    points[3] = memory_trace_point("after_restore", None, "the reader could not answer")
    trace = memory_trace(points)
    assert trace["leak_bytes"] is None
    assert trace["leaked"] is False


def test_the_four_points_keep_their_order():
    trace = memory_trace(_points())
    assert tuple(point["point"] for point in trace["points"]) == MEMORY_TRACE_POINTS


def test_an_unnamed_trace_point_is_refused():
    with pytest.raises(ValueError, match="is not one of the trace points"):
        memory_trace_point("during_dock", {"allocated_bytes": 1})


def test_a_point_that_could_not_be_taken_keeps_its_place_with_a_reason():
    point = memory_trace_point("peak", None, "the candidate did not construct")
    assert point["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert point["reason"] == "the candidate did not construct"
    assert point["allocated_bytes"] is None


def test_a_leaking_row_is_flagged_and_the_run_is_not_halted():
    """Not a halt. Halts are pre-registered; a threshold invented here would
    be a constant living in code, which section 9 forbids for exactly the
    reason that it could then be tuned after the data is seen.
    """
    from test_integrity import _row

    report = IntegrityReport()
    row = _row(horizon=125)
    row["cost"]["memory_trace"] = memory_trace(_points(after_restore=1_000 + 8_192))
    _validate_candidate_row(row, report)

    assert report.ok, report.problems
    # Keyed by candidate AND horizon: the same candidate is probed at several
    # rungs, and a key of the id alone would summarise a repeat offender as
    # one leak.
    assert report.flags["memory_leaks"] == {f"{row['candidate_id']}@N125": 8_192}


def test_the_same_candidate_leaking_at_two_rungs_is_counted_twice():
    """The defect the key exists to prevent: a dict keyed by candidate alone
    keeps only the last write, so a repeat offender reads as a one-off."""
    from test_integrity import _row

    report = IntegrityReport()
    for horizon, leak in ((50, 4_096), (125, 8_192)):
        row = _row(horizon=horizon)
        row["cost"]["memory_trace"] = memory_trace(
            _points(after_restore=1_000 + leak)
        )
        _validate_candidate_row(row, report)

    assert report.flags["memory_leaks"] == {
        "cand_0@N50": 4_096,
        "cand_0@N125": 8_192,
    }
