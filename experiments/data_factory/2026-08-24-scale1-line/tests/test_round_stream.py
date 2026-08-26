"""The record section 5.G reads and nobody wrote.

Protocol section 6.6. `late_labels` already derives both serial labels from
round rows, and it reads three fields out of them: `segment_index`,
`round_index` and `val_loss`. Nothing produced those rows.

That is the smaller half of the gap. The larger half is that a producer
written against its only consumer would have carried exactly those three
fields -- and the label set would then be frozen at collection time rather
than at analysis time, which is the one thing section 5.G exists to avoid.
So the tests here check what the record carries BEYOND what today's labels
need, and that the labels still fall out of it unchanged.
"""
from __future__ import annotations

import pytest

from scale1_line.growth_moment import TriggerObservation
from scale1_line.late_labels import build as build_labels
from scale1_line.ledger import Ledger
from scale1_line.round_record import (
    RoundRecord,
    comparable_trajectories,
    RoundStream,
    segment_trajectories,
)
from scale1_line.row_contract import MeasurementStatus


def _admission(fired: bool = False) -> TriggerObservation:
    return TriggerObservation(
        rule_id="stall_and_grow",
        window_drops=(0.04, 0.002),
        confirmed_reference=0.04,
        stall_ratio=0.05,
        gradient_rms=(7e-4,),
        gradient_floor=1.3e-5,
        verdicts={"stalled": True, "gradient_healthy": True, "fired": fired},
        thresholds={"stall_ratio": 0.10},
    )


def _record(round_index, segment_index, **overrides) -> RoundRecord:
    kwargs = dict(
        round_index=round_index,
        segment_index=segment_index,
        global_step=100 * round_index,
        tokens_consumed=32_768 * round_index,
        train_loss=3.0 - 0.01 * round_index,
        val_loss=3.2 - 0.01 * round_index,
        val_evaluated_at_step=100 * round_index,
        admission=_admission(),
        committed_block_gates={"block_0": 0.31, "block_1": 0.02},
    )
    kwargs.update(overrides)
    return RoundRecord(**kwargs)


# --- what the record carries ----------------------------------------------


def test_the_record_carries_more_than_the_labels_of_today_need():
    """`late_labels` reads three fields. A record shaped to its only consumer
    would freeze the label set at collection time."""
    row = _record(3, 1).as_row()
    needed_today = {"segment_index", "round_index", "val_loss"}
    assert needed_today <= set(row)
    assert set(row) - needed_today >= {
        "global_step",
        "tokens_consumed",
        "train_loss",
        "val_evaluated_at_step",
        "admission",
        "committed_block_gates",
    }


def test_the_committed_blocks_gates_are_kept_per_block():
    """A block whose gate decays toward zero over the rounds after its commit
    has been rejected by the chain in a way no label derived from validation
    loss can see."""
    row = _record(3, 1).as_row()
    assert row["committed_block_gates"] == {"block_0": 0.31, "block_1": 0.02}


def test_the_round_admission_reuses_the_growth_moment_shape():
    """The rule is evaluated every round. Two shapes for one reading is two
    schemas to keep in step forever."""
    row = _record(3, 1).as_row()
    assert row["admission"]["rule_id"] == "stall_and_grow"
    assert row["admission"]["window_drops"] == [0.04, 0.002]
    assert row["admission"]["verdicts"]["fired"] is False


def test_a_round_with_no_admission_reading_says_so():
    row = _record(3, 1, admission=None).as_row()
    assert row["admission"]["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert row["admission"]["reason"]


def test_a_validation_loss_with_no_evaluated_step_is_refused():
    """Validation does not run every round, so the index is the only thing
    that says which round the value belongs to."""
    with pytest.raises(ValueError, match="evaluated-at step"):
        _record(3, 1, val_evaluated_at_step=None)


def test_a_round_without_validation_is_recorded_as_such_not_as_zero():
    row = _record(3, 1, val_loss=None, val_evaluated_at_step=None).as_row()
    assert row["val_loss"] is None
    assert row["val_evaluated_at_step"] is None


# --- the stream -----------------------------------------------------------


def test_the_stream_refuses_to_go_backwards(tmp_path):
    """Section 5.G pairs the LAST row of one segment with the FIRST of the
    next. An out-of-order stream pairs the wrong two rounds, and nothing
    downstream could tell."""
    stream = RoundStream(Ledger(tmp_path / "rounds.jsonl", keyed=False))
    stream.append(_record(1, 0))
    stream.append(_record(2, 0))
    with pytest.raises(ValueError, match="must advance"):
        stream.append(_record(2, 0))


def test_the_stream_round_trips_through_the_ledger(tmp_path):
    path = tmp_path / "rounds.jsonl"
    stream = RoundStream(Ledger(path, keyed=False))
    for index in range(1, 4):
        stream.append(_record(index, 0))

    rows = list(Ledger(path, keyed=False).read_all())
    assert [row["round_index"] for row in rows] == [1, 2, 3]
    assert rows[0]["admission"]["thresholds"]["stall_ratio"] == 0.10


# --- the labels still fall out of it --------------------------------------


def test_the_serial_labels_derive_from_the_raw_stream_unchanged(tmp_path):
    """The point of the stream: today's two scalars are derivable from it, and
    so is a label nobody has proposed yet."""
    path = tmp_path / "rounds.jsonl"
    stream = RoundStream(Ledger(path, keyed=False))
    for index in range(1, 4):
        stream.append(_record(index, 2))
    for index in range(4, 10):
        stream.append(_record(index, 3))
    stream.append(_record(10, 4))

    rows = list(Ledger(path, keyed=False).read_all())
    labels = build_labels(
        committing_segment_index=2, chain_depth_at_commit=2, round_rows=rows
    )
    assert labels.segment_persistence_rounds == 6
    assert labels.persistence_censored is False


def test_a_truncated_stream_yields_censored_never_survived(tmp_path):
    """The mutation this test exists for: a tour that ended while a segment
    was still running must never produce a survival label. Cut off at six and
    survived six are opposite findings."""
    path = tmp_path / "rounds.jsonl"
    stream = RoundStream(Ledger(path, keyed=False))
    for index in range(1, 4):
        stream.append(_record(index, 2))
    for index in range(4, 10):
        stream.append(_record(index, 3))

    rows = list(Ledger(path, keyed=False).read_all())
    labels = build_labels(
        committing_segment_index=2, chain_depth_at_commit=2, round_rows=rows
    )
    assert labels.segment_persistence_rounds == 6
    assert labels.persistence_censored is True, (
        "a segment cut short by the tour ending was reported as a block that "
        "survived that many rounds"
    )


# --- two paths to the same numbers ----------------------------------------


def test_the_segment_trajectories_reconstruct_what_the_decider_recorded(tmp_path):
    """Section 6.5's `SegmentHistory` is emitted by the decider at event open;
    these are rebuilt from the stream afterwards. Different code, different
    time, same quantities -- so a disagreement means one of them is wrong, and
    without both neither would ever be checked."""
    from scale1_line.growth_moment import SegmentHistory

    path = tmp_path / "rounds.jsonl"
    stream = RoundStream(Ledger(path, keyed=False))
    for index in range(1, 5):
        stream.append(_record(index, 7))

    rebuilt = comparable_trajectories(
        segment_trajectories(list(Ledger(path, keyed=False).read_all()), 7)
    )
    declared = comparable_trajectories(SegmentHistory(
        train_loss=tuple(3.0 - 0.01 * i for i in range(1, 5)),
        train_steps=tuple(100 * i for i in range(1, 5)),
        validation_loss=tuple(3.2 - 0.01 * i for i in range(1, 5)),
        validation_steps=tuple(100 * i for i in range(1, 5)),
        segment_index=7,
    ).as_payload())

    assert rebuilt["train_steps"] == declared["train_steps"]
    assert rebuilt["validation_steps"] == declared["validation_steps"]
    for key in ("train_loss", "validation_loss"):
        for rebuilt_value, declared_value in zip(rebuilt[key], declared[key]):
            assert rebuilt_value == pytest.approx(declared_value)


def test_a_round_that_skipped_validation_leaves_no_hole_in_the_rebuild(tmp_path):
    """The validation curve is shorter than the train curve, and each keeps
    its own step indices -- which is exactly why both carry them."""
    path = tmp_path / "rounds.jsonl"
    stream = RoundStream(Ledger(path, keyed=False))
    stream.append(_record(1, 0))
    stream.append(_record(2, 0, val_loss=None, val_evaluated_at_step=None))
    stream.append(_record(3, 0))

    rebuilt = segment_trajectories(list(Ledger(path, keyed=False).read_all()), 0)
    assert len(rebuilt["train_loss"]) == 3
    assert len(rebuilt["validation_loss"]) == 2
    assert rebuilt["validation_steps"] == [100, 300]


def test_a_restarted_stream_reads_its_watermark_off_the_file(tmp_path):
    """An in-memory watermark protects only a stream written by one process.

    This line is built around resume, so a tour restarted mid-way constructs a
    fresh `RoundStream` over an existing file -- and a watermark that started
    at nothing would let it append a round that comes BEFORE rounds already on
    disk. That is the out-of-order pairing the refusal exists for, reopened by
    the one path most likely to take it.
    """
    path = tmp_path / "rounds.jsonl"
    first = RoundStream(Ledger(path, keyed=False))
    first.append(_record(1, 3))
    first.append(_record(2, 3))

    resumed = RoundStream(Ledger(path, keyed=False))
    with pytest.raises(ValueError, match="must advance"):
        resumed.append(_record(1, 3))
    resumed.append(_record(3, 3))

    rows = list(Ledger(path, keyed=False).read_all())
    assert [row["round_index"] for row in rows] == [1, 2, 3]


def test_a_stream_over_a_missing_file_starts_clean(tmp_path):
    stream = RoundStream(Ledger(tmp_path / "nothing_yet.jsonl", keyed=False))
    stream.append(_record(0, 0))


def test_a_diverged_round_does_not_make_the_two_paths_disagree(tmp_path):
    """A NaN is what a diverged round writes. The decider's history keeps it
    and the rebuild drops it, so an unfiltered comparison would report a
    disagreement on a CORRECT run -- and a gate that cries wolf is a gate that
    gets loosened by hand."""
    from scale1_line.growth_moment import SegmentHistory

    path = tmp_path / "rounds.jsonl"
    stream = RoundStream(Ledger(path, keyed=False))
    stream.append(_record(1, 0))
    stream.append(_record(2, 0, val_loss=float("nan"), val_evaluated_at_step=200))
    stream.append(_record(3, 0))

    rebuilt = comparable_trajectories(
        segment_trajectories(list(Ledger(path, keyed=False).read_all()), 0)
    )
    declared = comparable_trajectories(
        SegmentHistory(
            train_loss=(2.99, 2.98, 2.97),
            train_steps=(100, 200, 300),
            validation_loss=(3.19, float("nan"), 3.17),
            validation_steps=(100, 200, 300),
            segment_index=0,
        ).as_payload()
    )
    assert rebuilt["validation_steps"] == declared["validation_steps"] == [100, 300]
    assert len(rebuilt["validation_loss"]) == 2
