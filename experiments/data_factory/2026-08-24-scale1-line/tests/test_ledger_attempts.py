"""Does an interrupted event replay without corrupting the ledger?

Protocol phase B-0, second sampling check. A resumed event re-probes and
appends a NEW attempt rather than overwriting. Three things must hold:
the full keys never collide, the reader takes the LAST attempt, and the
superseded attempts stay on disk and get reported.
"""
from __future__ import annotations

import json

import pytest

from scale1_line.ledger import Ledger, collides, key_of


def _row(
    *,
    candidate_id: str,
    horizon: int = 50,
    attempt_index: int = 0,
    event_index: int = 3,
    marker: str = "first",
    loss: float = 1.0,
) -> dict:
    return {
        "candidate_id": candidate_id,
        "N": horizon,
        "marker": marker,
        "loss": loss,
        "base_context": {
            "tour_index": 0,
            "chain_index": 2,
            "event_index": event_index,
        },
        "selection_context": {"attempt_index": attempt_index},
    }


def test_a_replayed_event_appends_an_attempt_and_never_collides(tmp_path):
    ledger = Ledger(tmp_path / "candidates.jsonl")
    for index in range(4):
        ledger.append(_row(candidate_id=f"cand_{index}", marker="first"))

    # The event is interrupted after cand_1 and replayed from cand_1 onward.
    for index in (1, 2, 3):
        cell = key_of(_row(candidate_id=f"cand_{index}")).cell
        attempt = ledger.next_attempt_index(cell=cell)
        assert attempt == 1
        ledger.append(
            _row(
                candidate_id=f"cand_{index}",
                attempt_index=attempt,
                marker="replay",
                loss=2.0,
            )
        )

    rows = list(ledger.read_all())
    assert len(rows) == 7
    assert collides(rows) == []

    latest = {row["candidate_id"]: row for row in ledger.read_latest_attempts()}
    assert latest["cand_0"]["marker"] == "first"
    for index in (1, 2, 3):
        assert latest[f"cand_{index}"]["marker"] == "replay"

    reported = ledger.multi_attempt_cells()
    assert len(reported) == 3
    assert all(attempts == [0, 1] for attempts in reported.values())


def test_a_repeated_full_key_is_reported_as_a_collision(tmp_path):
    """A repeated CELL is a resume; a repeated KEY is a bug."""
    ledger = Ledger(tmp_path / "candidates.jsonl")
    ledger.append(_row(candidate_id="cand_0", attempt_index=0, marker="a"))
    ledger.append(_row(candidate_id="cand_0", attempt_index=0, marker="b"))
    assert len(collides(ledger.read_all())) == 1


def test_the_same_candidate_at_two_horizons_is_two_cells(tmp_path):
    ledger = Ledger(tmp_path / "candidates.jsonl")
    ledger.append(_row(candidate_id="cand_0", horizon=50))
    ledger.append(_row(candidate_id="cand_0", horizon=125))
    assert collides(ledger.read_all()) == []
    assert ledger.multi_attempt_cells() == {}
    assert len(ledger.read_latest_attempts()) == 2


def test_the_same_candidate_in_two_events_is_two_cells(tmp_path):
    """The prior winner is re-probed every event; those are distinct rows."""
    ledger = Ledger(tmp_path / "candidates.jsonl")
    ledger.append(_row(candidate_id="reference_block", event_index=3))
    ledger.append(_row(candidate_id="reference_block", event_index=4))
    assert ledger.multi_attempt_cells() == {}
    assert len(ledger.read_latest_attempts()) == 2


def test_rows_are_stored_at_reduced_precision(tmp_path):
    """Protocol section 11: series dominate row size and are stored at 7
    significant digits, already beyond the precision of a bf16 signal."""
    ledger = Ledger(tmp_path / "candidates.jsonl", float_digits=7)
    row = _row(candidate_id="cand_0")
    row["series"] = [1.2345678901234, 2.3456789012345]
    ledger.append(row)
    stored = json.loads(ledger.path.read_text(encoding="utf-8").splitlines()[0])
    assert stored["series"] == [1.234568, 2.345679]


def test_an_unkeyable_row_is_refused(tmp_path):
    ledger = Ledger(tmp_path / "candidates.jsonl")
    with pytest.raises(ValueError, match="cannot be keyed"):
        ledger.append({"candidate_id": "cand_0", "N": 50})


# --------------------------------------------------------------------------
# A kill mid-append must not cost the rows that were already durable
# --------------------------------------------------------------------------


def _torn(path):
    """Simulate a process killed part-way through writing its last line."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"candidate_id": "half", "N": 5')


def test_a_torn_last_line_does_not_destroy_the_rows_before_it(tmp_path):
    ledger = Ledger(tmp_path / "candidates.jsonl")
    for index in range(3):
        ledger.append(_row(candidate_id=f"cand_{index}"))
    _torn(ledger.path)

    rows = list(ledger.read_all())
    assert len(rows) == 3
    assert [row["candidate_id"] for row in rows] == ["cand_0", "cand_1", "cand_2"]


def test_a_torn_tail_is_reported_rather_than_hidden(tmp_path):
    ledger = Ledger(tmp_path / "candidates.jsonl")
    ledger.append(_row(candidate_id="cand_0"))
    assert ledger.torn_tail() is None

    _torn(ledger.path)
    assert ledger.torn_tail() == '{"candidate_id": "half", "N": 5'


def test_truncating_removes_only_the_torn_line_and_only_when_torn(tmp_path):
    ledger = Ledger(tmp_path / "candidates.jsonl")
    ledger.append(_row(candidate_id="cand_0"))
    ledger.append(_row(candidate_id="cand_1"))

    # An intact file is never edited.
    assert ledger.truncate_torn_tail() is None
    assert len(list(ledger.read_all())) == 2

    _torn(ledger.path)
    removed = ledger.truncate_torn_tail()
    assert removed == '{"candidate_id": "half", "N": 5'
    assert len(list(ledger.read_all())) == 2

    # And the file is now a clean edge to append onto.
    ledger.append(_row(candidate_id="cand_2"))
    assert [row["candidate_id"] for row in ledger.read_all()] == [
        "cand_0",
        "cand_1",
        "cand_2",
    ]


def test_a_broken_line_that_is_not_the_last_still_raises(tmp_path):
    """Corruption in the MIDDLE is not a torn append; it is damage, and
    silently skipping it would edit collected data."""
    path = tmp_path / "candidates.jsonl"
    ledger = Ledger(path)
    ledger.append(_row(candidate_id="cand_0"))
    ledger.append(_row(candidate_id="cand_1"))

    lines = path.read_text(encoding="utf-8").splitlines()
    lines.insert(1, '{"broken": ')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="not valid JSON"):
        list(Ledger(path).read_all())
