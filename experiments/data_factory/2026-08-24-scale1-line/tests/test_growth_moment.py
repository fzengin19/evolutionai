"""What the growth moment leaves behind, and what it used to leave instead.

Protocol section 6.5. The event row carried `{"rule": "stall_and_grow",
"windows": 3}` -- the name of a rule and a constant copied out of the
pre-registration. That value is byte-identical on every event of every tour.
It records that an event happened; it records nothing about WHY, and "why"
is the whole content of the question "what learning regime was this candidate
tried in".
"""
from __future__ import annotations

import pathlib
import tempfile

import pytest

from scale1_line.growth_moment import (
    OPTIMIZER_SCHEMA_ID,
    TRAJECTORY_SCHEMA_ID,
    SegmentHistory,
    TriggerObservation,
    growth_moment_block,
    unobserved_trigger,
)
from scale1_line.integrity import IntegrityReport, _check_growth_moment
from scale1_line.row_contract import MeasurementStatus
from scale1_line.side_store import SideStore


def _store() -> SideStore:
    return SideStore(pathlib.Path(tempfile.mkdtemp()) / "store")


def _trigger(**overrides) -> TriggerObservation:
    kwargs = dict(
        rule_id="stall_and_grow",
        window_drops=(0.040, 0.0031, 0.0022, 0.0009),
        confirmed_reference=0.040,
        stall_ratio=0.0225,
        gradient_rms=(7.1e-4, 6.9e-4, 7.0e-4),
        gradient_floor=1.3e-5,
        verdicts={"stalled": True, "gradient_healthy": True, "fired": True},
        thresholds={"stall_ratio": 0.10, "gradient_floor_ratio": 0.01},
    )
    kwargs.update(overrides)
    return TriggerObservation(**kwargs)


def _history() -> SegmentHistory:
    return SegmentHistory(
        train_loss=(3.10, 3.04, 3.01, 3.00, 2.999),
        train_steps=(100, 200, 300, 400, 500),
        validation_loss=(3.20, 3.19, 3.19),
        validation_steps=(100, 200, 300),
        segment_index=4,
    )


# --- the trigger observation ----------------------------------------------


def test_the_row_carries_what_the_rule_read_not_what_it_was_called():
    """The inputs, so the statistic stays derivable offline -- section 6.1's
    rule applied to a decision instead of to a tensor."""
    value = _trigger().as_row_value()

    assert value["window_drops"] == [0.040, 0.0031, 0.0022, 0.0009]
    assert value["confirmed_reference"] == pytest.approx(0.040)
    assert value["gradient_rms"] and value["gradient_floor"] is not None
    # The ratio the rule computed is recomputable from the inputs beside it,
    # which is what makes the decision checkable rather than merely reported.
    assert value["stall_ratio"] == pytest.approx(
        value["window_drops"][-1] / value["confirmed_reference"], rel=0.5
    )


def test_the_thresholds_travel_with_the_reading():
    """A threshold that lives only in the code is a threshold that can move
    between the run and the analysis, with nothing in the data to show it."""
    value = _trigger().as_row_value()
    assert value["thresholds"]["stall_ratio"] == 0.10
    assert value["thresholds"]["gradient_floor_ratio"] == 0.01


def test_a_single_verdict_is_refused():
    """A stall with a live gradient and a stall caused by a dead one are
    opposite findings -- one says the model is out of capacity, the other says
    the run is broken -- and one boolean cannot tell them apart."""
    with pytest.raises(ValueError, match="separately"):
        _trigger(verdicts={"fired": True})


def test_a_ratio_that_could_not_be_computed_is_null_not_zero():
    """Zero is the strongest stall evidence there is. A missing reference must
    not be able to produce it."""
    value = _trigger(confirmed_reference=None, stall_ratio=None).as_row_value()
    assert value["stall_ratio"] is None
    assert value["confirmed_reference"] is None


def test_a_fire_through_the_grace_path_is_marked_as_one():
    """A fire that happened because no reference ever appeared is a different
    event from one that happened because the loss flattened."""
    assert _trigger(grace_path=True).as_row_value()["grace_path"] is True
    assert _trigger().as_row_value()["grace_path"] is False


def test_an_absent_observation_says_so_with_a_reason():
    value = unobserved_trigger("no admission rule was wired")
    assert value["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert value["reason"] == "no admission rule was wired"


# --- the trajectories -----------------------------------------------------


def test_the_trajectories_are_kept_verbatim_in_the_store():
    """The shape of the approach to a plateau is exactly what a summary
    destroys, and it is the evidence for what regime a candidate met."""
    store = _store()
    block = growth_moment_block(
        trigger=_trigger(), history=_history(), optimizer_moments=None, store=store
    )
    ref = block["segment_history"]
    assert ref["status"] == MeasurementStatus.MEASURED.value
    assert ref["schema_id"] == TRAJECTORY_SCHEMA_ID

    payload = store.get(ref)
    assert payload["train_loss"] == [3.10, 3.04, 3.01, 3.00, 2.999]
    assert payload["validation_loss"] == [3.20, 3.19, 3.19]
    assert payload["segment_index"] == 4


def test_a_validation_series_that_cannot_be_aligned_is_refused():
    """Validation is not evaluated every step. A bare list of losses with no
    step indices cannot be paired with anything afterwards, and pairing it by
    guess would produce features that are wrong and plausible."""
    with pytest.raises(ValueError, match="unpairable"):
        SegmentHistory(
            train_loss=(3.0,),
            train_steps=(100,),
            validation_loss=(3.2, 3.1),
            validation_steps=(100,),
            segment_index=0,
        )


def test_the_optimizer_moments_are_stored_not_reduced_to_a_saturation_scalar():
    """Saturation is not a defined quantity in this line. Inventing one here
    would be a threshold decided before anyone had seen what the moments look
    like -- store the readings, choose the statistic when there is data."""
    store = _store()
    moments = [
        {"layer": 0, "exp_avg_rms": 1.1e-4, "exp_avg_sq_rms": 2.2e-8},
        {"layer": 1, "exp_avg_rms": 9.0e-5, "exp_avg_sq_rms": 1.8e-8},
    ]
    block = growth_moment_block(
        trigger=_trigger(), history=None, optimizer_moments=moments, store=store
    )
    ref = block["optimizer_moments"]
    assert ref["schema_id"] == OPTIMIZER_SCHEMA_ID
    assert store.get(ref) == moments


def test_one_event_stores_one_history_however_many_candidates_read_it():
    """Per-EVENT, not per-candidate: a hundred candidates share one chain
    history, and content-addressing is what keeps that from costing a hundred
    copies -- the economy the base already gets from its checkpoint hash."""
    store = _store()
    first = growth_moment_block(
        trigger=_trigger(), history=_history(), optimizer_moments=None, store=store
    )
    second = growth_moment_block(
        trigger=_trigger(), history=_history(), optimizer_moments=None, store=store
    )
    assert first["segment_history"]["digest"] == second["segment_history"]["digest"]
    assert len(list(store.root.rglob("*.json.z"))) == 1


def test_without_a_store_the_block_says_so_instead_of_going_quiet():
    block = growth_moment_block(
        trigger=_trigger(), history=_history(), optimizer_moments=None, store=None
    )
    assert block["segment_history"]["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert "side store" in block["segment_history"]["reason"]


# --- the guard ------------------------------------------------------------


def test_an_event_with_no_opening_row_is_a_problem():
    report = IntegrityReport()
    _check_growth_moment(None, report)
    assert not report.ok


def test_an_unobserved_growth_moment_is_flagged_and_does_not_stop_the_event():
    """While `admission` is unwritten this is the honest state of the line.
    Turning it into a problem would make the guard block work rather than
    catch a defect; section 12's gate is where the flag bars a tour."""
    report = IntegrityReport()
    block = growth_moment_block(
        trigger=None,
        history=None,
        optimizer_moments=None,
        trigger_reason="no admission rule was wired",
    )
    _check_growth_moment({"growth_moment": block}, report)

    assert report.ok, report.problems
    assert report.flags["growth_moment_trigger_unobserved"] == "no admission rule was wired"
    assert "growth_moment_segment_history_unobserved" in report.flags


def test_an_unmeasured_section_with_no_reason_is_a_problem():
    """An absent measurement that does not say why is indistinguishable from
    one nobody attempted."""
    report = IntegrityReport()
    block = growth_moment_block(
        trigger=None, history=None, optimizer_moments=None, trigger_reason="x"
    )
    block["segment_history"] = {"status": MeasurementStatus.NOT_MEASURABLE.value}
    _check_growth_moment({"growth_moment": block}, report)
    assert not report.ok
    assert any("gives no reason" in problem for problem in report.problems)


def test_a_measured_growth_moment_raises_no_flag():
    report = IntegrityReport()
    block = growth_moment_block(
        trigger=_trigger(),
        history=_history(),
        optimizer_moments=[{"layer": 0}],
        store=_store(),
    )
    _check_growth_moment({"growth_moment": block}, report)
    assert report.ok
    assert report.flags == {}


# --- the block reaches the CANDIDATE rows, not only the event ---------------


def test_the_row_contract_requires_the_block_on_every_row():
    """A row whose growth context lives only in an event log is a row whose
    context an offline reader has to reconstruct, and a reconstruction is a
    step where it can go missing."""
    from test_measurement_families import _contract_row
    from scale1_line.row_contract import validate_row

    row = _contract_row()
    del row["growth_moment"]
    ok, why = validate_row(row)
    assert not ok
    assert "growth_moment" in why


def test_a_section_that_reports_nothing_and_gives_no_reason_is_refused():
    """An absent measurement that does not say why cannot be told from one
    nobody attempted, and those are different findings."""
    from test_measurement_families import _contract_row
    from scale1_line.row_contract import validate_row

    row = _contract_row()
    row["growth_moment"]["segment_history"] = {
        "status": MeasurementStatus.NOT_MEASURABLE.value,
        "reason": "  ",
    }
    ok, why = validate_row(row)
    assert not ok
    assert "does not say why" in why


def test_an_honest_unobserved_block_is_accepted_by_the_contract():
    """While `admission` is unwritten this is the true state of the line.
    Refusing it here would make the contract block work rather than catch a
    defect -- section 12's B-1 gate is where it becomes a bar to a tour."""
    from test_measurement_families import _contract_row
    from scale1_line.row_contract import validate_row

    ok, why = validate_row(_contract_row())
    assert ok, why


def test_every_candidate_row_of_one_event_shares_one_stored_history(tmp_path):
    """Per-EVENT is the whole economy. A hundred candidates referencing one
    entry is the same arrangement the base gets from its checkpoint hash."""
    from test_campaign import _campaign
    from scale1_line.ledger import Ledger

    store = _store()
    calls = {"n": 0}

    def read_growth_moment():
        # A DRIFTING reader. The chain does not stand still while an event
        # runs, so a reader called once per row would hand each candidate a
        # different history and the rows of one event would disagree about
        # the moment they all share. A stable stub cannot tell "read once"
        # from "read repeatedly and got lucky", so this one moves.
        calls["n"] += 1
        return growth_moment_block(
            trigger=_trigger(),
            history=SegmentHistory(
                train_loss=(3.10 - 0.001 * calls["n"],),
                train_steps=(100,),
                validation_loss=(3.20,),
                validation_steps=(100,),
                segment_index=4,
            ),
            optimizer_moments=[{"layer": 0, "exp_avg_rms": 1e-4}],
            store=store,
        )

    campaign = _campaign(tmp_path, pool_size=60, growth_moment=read_growth_moment)
    campaign.run_event()

    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())
    assert rows, "the event wrote no rows"
    digests = {
        row["growth_moment"]["segment_history"]["digest"] for row in rows
    }
    assert len(digests) == 1, "the rows of one event disagree about their history"
    assert calls["n"] == 1, (
        f"the growth moment was read {calls['n']} times for one event; it must "
        "be read once, or the trajectories move underneath the candidates that "
        "are supposed to share them"
    )
    # One entry per distinct payload -- the history and the moments -- not one
    # per candidate.
    assert len(list(store.root.rglob("*.json.z"))) == 2
