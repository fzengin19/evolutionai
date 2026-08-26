"""The event stream, and picking a tour back up without drifting.

Protocol phase B requires that promotion membership recomputed from the logged
rows reproduces the original plan after a simulated crash. That is the central
test here; everything else supports it.
"""
from __future__ import annotations

from scale1_line.growth_moment import growth_moment_block

import pytest

from scale1_line.event_log import EventKey, EventLog, EventPhase
from scale1_line.lanes import Lane
from scale1_line.ledger import Ledger
from scale1_line.preregistration import POOL_SIZE
from scale1_line.promotion import plan_promotion
from scale1_line.resume import (
    inspect,
    membership_matches,
    recompute_membership,
)
from scale1_line.row_contract import Horizon
from scale1_line.tour_governor import from_event_log


def _key(event: int, attempt: int = 0) -> EventKey:
    return EventKey(
        tour_index=0, chain_index=event, event_index=event, attempt_index=attempt
    )


def _open(log: EventLog, event: int, attempt: int = 0) -> None:
    log.open_event(
        key=_key(event, attempt),
        growth_moment=growth_moment_block(
            trigger=None,
            history=None,
            optimizer_moments=None,
            trigger_reason="this fixture is about resume, not about admission",
        ),
        chain_context={"round_index": 100 + event, "global_step": 5_000 * event},
        candidate_pool_size=POOL_SIZE,
        seeds={"candidate_generator": 1, "crn": 2},
    )


def _close(log: EventLog, event: int, outcome: str, attempt: int = 0) -> None:
    log.close_event(
        key=_key(event, attempt),
        promotion=[],
        rescue=None,
        reference=[],
        null_canary={"passed": True},
        extreme_horizon=None,
        winner=f"cand_{event}",
        winner_horizon=int(Horizon.N1000),
        commit_outcome=outcome,
    )


def test_an_event_is_visible_the_moment_it_starts(tmp_path):
    """An interrupted event must look like one that started and did not
    finish, not like one that never happened."""
    log = EventLog(tmp_path / "event_log.jsonl")
    _open(log, 0)
    rows = log.rows()
    assert len(rows) == 1
    assert rows[0]["phase"] == EventPhase.OPENED.value
    assert log.closed_events() == []
    assert len(log.unpaired_openings()) == 1


def test_a_completed_event_pairs_its_opening(tmp_path):
    log = EventLog(tmp_path / "event_log.jsonl")
    _open(log, 0)
    _close(log, 0, "committed")
    assert log.unpaired_openings() == []
    assert len(log.closed_events()) == 1


def test_the_governor_reads_commits_from_the_closed_rows(tmp_path):
    log = EventLog(tmp_path / "event_log.jsonl")
    for event, outcome in enumerate(
        ["committed", "rolled_back", "committed", "committed"]
    ):
        _open(log, event)
        _close(log, event, outcome)
    governor = from_event_log(log.closed_events())
    assert governor.commits == 3
    assert governor.rollbacks == 1


def test_an_event_re_probed_after_a_crash_takes_the_next_attempt_index(tmp_path):
    log = EventLog(tmp_path / "event_log.jsonl")
    _open(log, 0)
    _close(log, 0, "committed")
    _open(log, 1)  # crashed here
    assert log.next_attempt_index(tour_index=0, chain_index=1, event_index=1) == 1
    assert log.next_attempt_index(tour_index=0, chain_index=0, event_index=0) == 1


# --------------------------------------------------------------------------
# Membership reconstruction: the phase-B crash test
# --------------------------------------------------------------------------


def _candidate_row(
    *, candidate_id: str, lane: str, horizon: int, event: int, attempt: int = 0
) -> dict:
    return {
        "candidate_id": candidate_id,
        "N": horizon,
        "base_context": {"tour_index": 0, "chain_index": 2, "event_index": event},
        "selection_context": {"lane": lane, "attempt_index": attempt},
    }


def test_membership_recomputed_from_rows_reproduces_the_original_plan(tmp_path):
    """The central resume property. An in-memory plan is exactly what a crash
    destroys, so the rows are the authority."""
    ranked = [f"cand_{index:03d}" for index in range(60)]
    plan = plan_promotion(
        horizon=Horizon.N125,
        ranked=ranked,
        eligible_for_blind_draw=ranked,
        signatures={c: f"family_{i % 7}" for i, c in enumerate(ranked)},
        seed=17,
        candidate_pool_size=POOL_SIZE,
    )

    ledger = Ledger(tmp_path / "candidates.jsonl")
    for draw in plan.ledger.draws:
        for candidate in draw.members:
            ledger.append(
                _candidate_row(
                    candidate_id=candidate,
                    lane=draw.lane.value,
                    horizon=int(Horizon.N125),
                    event=4,
                )
            )

    # The crash: nothing in memory survives. Rebuild from the file alone.
    reconstructed = recompute_membership(
        list(Ledger(tmp_path / "candidates.jsonl").read_all()), event_index=4
    )
    original = {
        int(Horizon.N125): {
            draw.lane.value: tuple(sorted(draw.members))
            for draw in plan.ledger.draws
            if draw.members
        }
    }
    ok, why = membership_matches(reconstructed, original)
    assert ok, why


def test_a_re_probed_candidate_contributes_once_and_the_last_attempt_wins(tmp_path):
    ledger = Ledger(tmp_path / "candidates.jsonl")
    ledger.append(
        _candidate_row(candidate_id="a", lane="top", horizon=50, event=1, attempt=0)
    )
    ledger.append(
        _candidate_row(candidate_id="a", lane="top", horizon=50, event=1, attempt=1)
    )
    ledger.append(
        _candidate_row(candidate_id="b", lane="bottom", horizon=50, event=1)
    )
    membership = recompute_membership(list(ledger.read_all()), event_index=1)
    assert membership[50]["top"] == ("a",)
    assert membership[50]["bottom"] == ("b",)


def test_the_reconstruction_is_order_stable(tmp_path):
    """Two resumes of the same log must produce the same membership."""
    rows = [
        _candidate_row(candidate_id=cid, lane="outcome_blind_random", horizon=125, event=0)
        for cid in ("c", "a", "b")
    ]
    assert recompute_membership(rows, event_index=0) == recompute_membership(
        list(reversed(rows)), event_index=0
    )


def test_rows_from_another_event_do_not_leak_into_the_reconstruction(tmp_path):
    rows = [
        _candidate_row(candidate_id="a", lane="top", horizon=50, event=1),
        _candidate_row(candidate_id="z", lane="top", horizon=50, event=2),
    ]
    membership = recompute_membership(rows, event_index=1)
    assert membership[50]["top"] == ("a",)


def test_a_row_without_a_lane_is_skipped_rather_than_guessed(tmp_path):
    rows = [
        {
            "candidate_id": "a",
            "N": 50,
            "base_context": {"tour_index": 0, "chain_index": 0, "event_index": 0},
            "selection_context": {"attempt_index": 0},
        }
    ]
    assert recompute_membership(rows, event_index=0) == {}


def test_a_mismatch_is_reported_as_a_defect_not_absorbed():
    ok, why = membership_matches(
        {125: {"top": ("a", "b")}}, {125: {"top": ("a", "c")}}
    )
    assert not ok
    assert "N=125" in why


# --------------------------------------------------------------------------
# The whole resume path
# --------------------------------------------------------------------------


def test_a_resume_reads_everything_it_needs_from_disk_alone(tmp_path):
    log = EventLog(tmp_path / "event_log.jsonl")
    ledger = Ledger(tmp_path / "candidates.jsonl")

    for event, outcome in enumerate(["committed", "committed", "rolled_back"]):
        _open(log, event)
        _close(log, event, outcome)
    # Event 3 opened and crashed mid-probe.
    _open(log, 3)
    for candidate, lane in (("a", "top"), ("b", "outcome_blind_random")):
        ledger.append(
            _candidate_row(candidate_id=candidate, lane=lane, horizon=50, event=3)
        )

    state = inspect(
        candidate_ledger=ledger,
        event_rows=log.closed_events(),
        unpaired_openings=log.unpaired_openings(),
    )
    assert state.committed_growths == 2
    assert state.rollbacks == 1
    assert state.events_completed == 3
    assert state.interrupted_event == 3
    assert state.next_attempt_index == 1
    assert state.lane_members(horizon=50, lane=Lane.TOP) == ("a",)
    assert state.lane_members(
        horizon=50, lane=Lane.OUTCOME_BLIND_RANDOM
    ) == ("b",)


def test_a_clean_tour_has_nothing_to_resume(tmp_path):
    log = EventLog(tmp_path / "event_log.jsonl")
    ledger = Ledger(tmp_path / "candidates.jsonl")
    _open(log, 0)
    _close(log, 0, "committed")
    state = inspect(
        candidate_ledger=ledger,
        event_rows=log.closed_events(),
        unpaired_openings=log.unpaired_openings(),
    )
    assert state.interrupted_event is None
    assert state.membership == {}
    assert state.committed_growths == 1


def test_the_resume_state_serializes_for_the_record(tmp_path):
    ledger = Ledger(tmp_path / "candidates.jsonl")
    log = EventLog(tmp_path / "event_log.jsonl")
    _open(log, 0)
    ledger.append(_candidate_row(candidate_id="a", lane="top", horizon=50, event=0))
    payload = inspect(
        candidate_ledger=ledger,
        event_rows=log.closed_events(),
        unpaired_openings=log.unpaired_openings(),
    ).as_dict()
    assert payload["interrupted_event"] == 0
    assert payload["membership"]["50"]["top"] == ["a"]
