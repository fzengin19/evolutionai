"""The commit governor, the fresh-run guard, and the serial-only labels.

Protocol phase B requires the governor to stop exactly at fifteen commits and
never mid-round, and requires the segment-persistence label to exist for a
committed block. Both are here, together with the censoring rule that makes
the last block of a tour reportable at all.
"""
from __future__ import annotations

import pytest

from scale1_line.fresh_run_guard import (
    CLOSED_ARTIFACTS,
    DirtyRunDirectory,
    inspect,
    require_fresh,
    require_resumable,
)
from scale1_line.late_labels import build, realized_validation_gain, segment_persistence
from scale1_line.preregistration import (
    COMMITTED_GROWTHS_PER_TOUR,
    CONSECUTIVE_ROLLBACKS_THAT_SEAL_A_TOUR,
)
from scale1_line.tour_governor import (
    CommitOutcome,
    StopReason,
    TourGovernor,
    from_event_log,
    stop_flag,
)


# --------------------------------------------------------------------------
# The governor
# --------------------------------------------------------------------------


def test_the_governor_counts_commits_not_attempts():
    """The defect this module exists for: the engine's counter counts entries,
    so a run with rollbacks would stop before the chain got deep."""
    governor = TourGovernor()
    for _ in range(10):
        governor.record(CommitOutcome.ROLLED_BACK)
        governor.record(CommitOutcome.COMMITTED)
    assert governor.events == 20
    assert governor.commits == 10
    assert governor.rollbacks == 10
    assert not governor.should_stop, (
        "ten commits after twenty attempts is not a finished tour"
    )


def test_the_governor_stops_exactly_at_the_target():
    governor = TourGovernor()
    for index in range(COMMITTED_GROWTHS_PER_TOUR):
        assert not governor.should_stop, f"stopped early at commit {index}"
        governor.record(CommitOutcome.COMMITTED)
    assert governor.should_stop
    assert governor.stop_reason is StopReason.TARGET_REACHED
    assert governor.seal()["committed_growths"] == COMMITTED_GROWTHS_PER_TOUR


def test_one_extra_event_after_the_target_is_kept_and_counted_separately():
    """The sentinel is read between rounds, so an in-flight campaign always
    finishes. That data was measured honestly and is kept."""
    governor = TourGovernor()
    for _ in range(COMMITTED_GROWTHS_PER_TOUR + 1):
        governor.record(CommitOutcome.COMMITTED)
    sealed = governor.seal()
    assert sealed["committed_growths"] == COMMITTED_GROWTHS_PER_TOUR + 1
    assert sealed["events"] == COMMITTED_GROWTHS_PER_TOUR + 1
    assert sealed["events_beyond_target"] == 1
    assert sealed["reached_target"] is True


def test_a_rollback_loop_seals_the_tour():
    governor = TourGovernor()
    governor.record(CommitOutcome.COMMITTED)
    for _ in range(CONSECUTIVE_ROLLBACKS_THAT_SEAL_A_TOUR):
        governor.record(CommitOutcome.ROLLED_BACK)
    assert governor.should_stop
    assert governor.stop_reason is StopReason.ROLLBACK_LOOP


def test_a_commit_resets_the_rollback_streak():
    governor = TourGovernor()
    for _ in range(CONSECUTIVE_ROLLBACKS_THAT_SEAL_A_TOUR - 1):
        governor.record(CommitOutcome.ROLLED_BACK)
    governor.record(CommitOutcome.COMMITTED)
    for _ in range(CONSECUTIVE_ROLLBACKS_THAT_SEAL_A_TOUR - 1):
        governor.record(CommitOutcome.ROLLED_BACK)
    assert not governor.should_stop


def test_the_first_stop_reason_wins():
    governor = TourGovernor()
    for _ in range(COMMITTED_GROWTHS_PER_TOUR):
        governor.record(CommitOutcome.COMMITTED)
    governor.request_stop(StopReason.OPERATOR_STOP)
    assert governor.stop_reason is StopReason.TARGET_REACHED


def test_an_early_exit_is_a_first_class_outcome():
    """A partial tour is valid data, sealed with an explicit reason."""
    governor = TourGovernor()
    for _ in range(4):
        governor.record(CommitOutcome.COMMITTED)
    governor.request_stop(StopReason.INFRASTRUCTURE_FAULT)
    sealed = governor.seal()
    assert sealed["stop_reason"] == "infrastructure_fault"
    assert sealed["reached_target"] is False
    assert sealed["committed_growths"] == 4


def test_the_governor_rebuilds_from_the_event_log_on_disk():
    """An in-memory counter is exactly what a crash destroys."""
    entries = [
        {"commit_outcome": "committed"},
        {"commit_outcome": "rolled_back"},
        {"commit_outcome": "committed"},
        {"note": "an entry that is not a growth outcome"},
    ]
    governor = from_event_log(entries)
    assert governor.commits == 2
    assert governor.rollbacks == 1
    assert governor.events == 3


def test_the_stop_flag_is_the_engines_own_seam():
    governor = TourGovernor()
    flag = stop_flag(governor)
    assert flag() is False
    governor.request_stop(StopReason.OPERATOR_STOP)
    assert flag() is True


def test_no_clock_can_end_a_tour():
    """Protocol H1, tested by BEHAVIOUR: the governor's answer must not move
    when the clock does.

    The previous version of this test grepped the module's source for four
    spellings of "time". It passed for `time.perf_counter`, `time.monotonic_ns`
    and `datetime.utcnow`, and it only ever looked at one module -- so it
    enforced "this file does not contain these four strings" while claiming to
    enforce "no time budget anywhere". A source-presence assertion survives
    every mutation that keeps the text and changes the meaning.
    """
    import time as time_module

    governor = TourGovernor(target_commits=15)
    governor.record(CommitOutcome.COMMITTED)

    real_monotonic = time_module.monotonic
    real_time = time_module.time
    try:
        # Jump the clock forward by a year, twice, in both readings any
        # implementation could plausibly consult.
        offset = 365 * 24 * 3600.0
        time_module.monotonic = lambda: real_monotonic() + offset
        time_module.time = lambda: real_time() + offset
        assert governor.should_stop is False
        assert governor.stop_reason is None

        offset *= 2
        assert governor.should_stop is False
    finally:
        time_module.monotonic = real_monotonic
        time_module.time = real_time

    # And the thing that DOES end a tour still ends it.
    for _ in range(14):
        governor.record(CommitOutcome.COMMITTED)
    assert governor.should_stop is True


def test_no_module_of_this_line_reads_a_clock_to_make_a_decision():
    """H1 says "anywhere", so the scan covers the whole line, not one module.

    Wall-clock READINGS are legitimate and expected: step timings are recorded
    as data under H6, and the cost model consumes them. What H1 forbids is a
    clock deciding anything. The two are told apart by where the reading goes:
    a module that both reads a clock and branches on the elapsed value is the
    violation, and the allowlist below names the two modules that only ever
    record it.
    """
    import ast

    from pathlib import Path

    RECORDS_ONLY = {"step_series.py", "probe_runner.py"}
    CLOCK_NAMES = {"time", "monotonic", "perf_counter", "monotonic_ns",
                   "time_ns", "process_time", "now", "utcnow", "today"}

    code_dir = Path(__file__).resolve().parent.parent / "code"
    offenders = []
    for path in sorted(code_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        reads_clock = any(
            isinstance(node, ast.Attribute) and node.attr in CLOCK_NAMES
            for node in ast.walk(tree)
        )
        if reads_clock and path.name not in RECORDS_ONLY:
            offenders.append(path.name)
    assert not offenders, (
        f"{offenders} read a clock; under H1 a clock may be RECORDED but may "
        "never decide anything, so a new reader must be reviewed and either "
        "removed or added to the records-only allowlist with a reason"
    )


# --------------------------------------------------------------------------
# The fresh-run guard
# --------------------------------------------------------------------------


def test_a_missing_directory_is_clean(tmp_path):
    assert require_fresh(tmp_path / "tour_0").clean


def test_an_empty_directory_is_clean(tmp_path):
    assert require_fresh(tmp_path).clean


@pytest.mark.parametrize("artifact", CLOSED_ARTIFACTS)
def test_any_closed_artifact_refuses_a_fresh_start(tmp_path, artifact):
    target = tmp_path / artifact
    if "." in artifact:
        target.write_text("{}", encoding="utf-8")
    else:
        target.mkdir()
    with pytest.raises(DirtyRunDirectory, match="already holds run artifacts"):
        require_fresh(tmp_path)
    assert artifact in inspect(tmp_path).found


def test_a_resume_requires_what_a_fresh_start_forbids(tmp_path):
    with pytest.raises(DirtyRunDirectory, match="nothing to resume"):
        require_resumable(tmp_path)
    (tmp_path / "event_log.jsonl").write_text("", encoding="utf-8")
    assert require_resumable(tmp_path).found == ("event_log.jsonl",)


# --------------------------------------------------------------------------
# The serial-only labels
# --------------------------------------------------------------------------


def _rounds(segments: dict[int, list[float | None]]) -> list[dict]:
    rows = []
    round_index = 0
    for segment_index in sorted(segments):
        for val_loss in segments[segment_index]:
            rows.append(
                {
                    "round_index": round_index,
                    "segment_index": segment_index,
                    "val_loss": val_loss,
                }
            )
            round_index += 1
    return rows


def test_segment_persistence_counts_the_following_segment():
    """Uncensored means the following segment ENDED WITH A COMMIT, which is
    what a segment beyond it proves."""
    rows = _rounds({2: [3.0] * 5, 3: [2.9] * 11, 4: [2.8] * 2})
    rounds, censored = segment_persistence(committing_segment_index=2, round_rows=rows)
    assert rounds == 11
    assert censored is False


def test_the_last_block_of_a_tour_is_right_censored():
    """There is no following segment, so the label is censored -- not short."""
    rows = _rounds({2: [3.0] * 5})
    rounds, censored = segment_persistence(committing_segment_index=2, round_rows=rows)
    assert rounds is None
    assert censored is True


def test_the_last_committed_block_of_a_SEALED_tour_is_still_censored():
    """The defect this rule was rewritten to remove.

    The earlier version read censoring off an inverted `tour_sealed` flag, so
    the last committed block of a finished tour came back `censored = False`:
    reported as having SURVIVED eleven rounds when the truth is that its
    segment was cut off at eleven by the tour ending. Those are opposite
    findings, and section 5.G says this block is right-censored.
    """
    rows = _rounds({2: [3.0] * 5, 3: [2.9] * 11})
    rounds, censored = segment_persistence(committing_segment_index=2, round_rows=rows)
    assert rounds == 11
    assert censored is True


def test_a_running_tour_reports_a_lower_bound_as_censored():
    rows = _rounds({2: [3.0] * 5, 3: [2.9] * 4})
    rounds, censored = segment_persistence(committing_segment_index=2, round_rows=rows)
    assert rounds == 4
    assert censored is True, "the segment may still grow, so 4 is a lower bound"


def test_realized_gain_is_the_boundary_pair_and_positive_means_improved():
    rows = _rounds({2: [3.5, 3.2, 3.0], 3: [2.8, 2.7]})
    assert realized_validation_gain(
        committing_segment_index=2, round_rows=rows
    ) == pytest.approx(0.2)


def test_a_regression_across_the_boundary_is_negative():
    rows = _rounds({2: [3.0], 3: [3.4]})
    assert realized_validation_gain(
        committing_segment_index=2, round_rows=rows
    ) == pytest.approx(-0.4)


def test_the_gain_is_null_while_the_next_segment_does_not_exist():
    """Never imputed: an absent gain and a zero gain mean different things."""
    rows = _rounds({2: [3.0, 2.9]})
    assert realized_validation_gain(committing_segment_index=2, round_rows=rows) is None


def test_a_missing_validation_loss_yields_null_rather_than_a_guess():
    rows = _rounds({2: [3.0, None], 3: [2.8]})
    assert realized_validation_gain(committing_segment_index=2, round_rows=rows) is None


def test_the_segment_index_does_not_reset_on_rollback():
    """The join is durable because the index advances on commit only."""
    rows = _rounds({5: [3.0, 2.95], 6: [2.9] * 7, 7: [2.85]})
    labels = build(
        committing_segment_index=5,
        chain_depth_at_commit=5,
        round_rows=rows,
    )
    assert labels.segment_persistence_rounds == 7
    assert labels.realized_validation_gain == pytest.approx(0.05)
    assert labels.chain_depth_at_commit == 5


def test_the_label_block_is_flat_and_self_describing():
    rows = _rounds({0: [3.0], 1: [2.9]})
    block = build(
        committing_segment_index=0,
        chain_depth_at_commit=0,
        round_rows=rows,
    ).as_row_block()
    assert set(block) == {
        "segment_persistence_rounds",
        "persistence_censored",
        "realized_validation_gain",
        "chain_depth_at_commit",
        "committing_segment_index",
    }
