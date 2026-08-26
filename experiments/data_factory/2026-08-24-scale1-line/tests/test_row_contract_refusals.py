"""The contract refusing rows that used to pass (protocol section 9.5).

Every refusal here corresponds to a row shape the validator ACCEPTED before
this pass. That matters more than the count: section 9.5 exists because this
line's recurring defect is a row that validates while carrying nothing, and on
2026-08-26 every candidate that failed to construct was promoted to N125, N400
and N1000, filling the bottom quota at every deep horizon with rows carrying no
series at all. Nothing about the run looked wrong. The quota was met and the
rows were present.

A contract that accepts a hollow row is not a contract.
"""
from __future__ import annotations

import pytest

from test_measurement_families import _contract_row, _probe_block

from scale1_line.capture_schedule import ACTIVATION_SAMPLE_ROWS, capture_steps
from scale1_line.row_contract import STEP_ALIGNED_SERIES, validate_row
from scale1_line.step_series import StepSeries


def _refuse(row) -> str:
    ok, why = validate_row(row)
    assert not ok, "the contract accepted a row it should have refused"
    return why


# --- the probe block ------------------------------------------------------


def test_a_row_at_a_real_horizon_with_no_probe_block_is_refused():
    """`probe is None` returned VALID. A row about a probe that left no trace
    is not a degraded measurement."""
    row = _contract_row()
    del row["probe"]
    assert "probe is required" in _refuse(row)


def test_a_null_loss_series_no_longer_short_circuits_every_other_check():
    """The old validator returned valid the moment the loss series was null --
    so the one row shape most likely to be hollow was the one shape that
    skipped every check."""
    row = _contract_row()
    row["probe"]["crn_grown_loss_series"] = None
    assert "crn_grown_loss_series" in _refuse(row)


@pytest.mark.parametrize("series", STEP_ALIGNED_SERIES)
def test_every_step_aligned_series_is_checked_not_just_the_one(series):
    """Only the layer-gradient series was length-checked. Twenty-two others
    could be any length, or missing, and the row still validated."""
    row = _contract_row()
    row["probe"][series] = row["probe"][series][:-1]
    assert "step-aligned" in _refuse(row)


@pytest.mark.parametrize("series", STEP_ALIGNED_SERIES)
def test_a_missing_series_is_refused(series):
    row = _contract_row()
    del row["probe"][series]
    assert series in _refuse(row)


def test_a_completed_probe_shorter_than_it_was_asked_for_is_refused():
    """A truncated run wearing a completed label."""
    row = _contract_row()
    row["probe"]["steps_requested"] = row["probe"]["steps_requested"] + 5
    assert "recorded steps against" in _refuse(row)


def test_a_completed_probe_with_no_steps_at_all_is_refused():
    row = _contract_row()
    row["probe"] = _probe_block(125, steps=0)
    assert "no steps at all" in _refuse(row)


def test_an_unbuilt_candidates_empty_series_are_still_accepted():
    """The length rule binds a probe that CLAIMS to have completed. A
    candidate that never constructed recorded nothing, and that is data."""
    row = _contract_row()
    row["probe"] = {
        "probe_status": "construct_failed",
        "steps_requested": 125,
        **{name: [] for name in STEP_ALIGNED_SERIES},
    }
    ok, why = validate_row(row)
    assert ok, why


def test_the_contracts_series_list_matches_what_the_collector_emits():
    """Two independent statements of one fact.

    The contract names the series a row must carry; `StepSeries` decides what
    a row gets. A series added to the collector and forgotten here would
    silently escape the alignment check -- which is how a new measurement
    becomes a measurement nobody validates.
    """
    emitted = set(StepSeries().as_probe_block())
    assert emitted == set(STEP_ALIGNED_SERIES), (
        "the collector and the contract disagree about which series exist: "
        f"only in collector {emitted - set(STEP_ALIGNED_SERIES)}, "
        f"only in contract {set(STEP_ALIGNED_SERIES) - emitted}"
    )


# --- the pre-registered sample geometry -----------------------------------


def test_a_short_activation_sample_is_refused():
    """Effective rank over a dim-wide output is capped at the row count, so a
    128-row sample at scale_1 reports a BOUND as though it were a
    measurement -- produced by a working sampler, and wrong."""
    row = _contract_row()
    row["representation"]["sample_size"] = 128
    assert "pre-registered" in _refuse(row)


def test_a_capture_point_at_the_wrong_geometry_is_refused():
    """A schedule that may not shrink is worth nothing if the SAMPLE may."""
    row = _contract_row()
    row["representation"]["captures"][0]["output"]["shape"] = [64, 2]
    assert "geometry" in _refuse(row)


def test_the_geometry_comes_from_the_pre_registration_not_from_the_contract():
    """One definition. Two would be two numbers that can drift, and the
    drifting one would be the one nobody is reading."""
    from scale1_line import preregistration

    assert preregistration.ACTIVATION_SAMPLE_ROWS is ACTIVATION_SAMPLE_ROWS


def test_captures_are_checked_even_when_the_family_reports_nothing():
    """The branch a broken capture path actually takes. A writer that omitted
    the key entirely would otherwise sail through the branch carrying no
    reading."""
    row = _contract_row()
    row["probe"]["probe_status"] = "failed"
    row["representation"] = {
        "status": "not_measurable",
        "reason": "the sampler failed",
    }
    assert "captures must be a list" in _refuse(row)


# --- the growth moment ----------------------------------------------------


def test_a_measured_growth_moment_section_with_no_digest_is_refused():
    """The capture-point rule of section 6.3, closed there and reopened one
    section over: a section claiming a payload the store does not hold fails
    only when someone finally reads it."""
    row = _contract_row()
    row["growth_moment"]["segment_history"] = {"status": "measured", "reason": ""}
    assert "references no stored bytes" in _refuse(row)


def test_the_capture_schedule_and_the_geometry_are_both_checked():
    """The two halves of section 9.6, together. A row that visited every
    scheduled step at the wrong sample size passes one and fails the other."""
    row = _contract_row()
    assert [p["step_index"] for p in row["representation"]["captures"]] == list(
        capture_steps(row["probe"]["steps_requested"])
    )
    assert row["representation"]["sample_size"] == ACTIVATION_SAMPLE_ROWS
    ok, why = validate_row(row)
    assert ok, why
