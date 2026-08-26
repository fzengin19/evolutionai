"""The event stream: one row per growth event, written as the event happens.

Protocol section 10. The event log is the durable record of what a campaign
DID, as opposed to what its candidates measured. It is what the tour governor
tails, what a resume rebuilds from, and what an integrity report reads.

Written incrementally rather than at the end of an event, in two parts:

* an OPENING row the moment the trigger fires, so an event interrupted
  half-way is visible as an event that started and did not finish -- not as an
  event that never happened;
* a CLOSING row carrying the promotion ledger, the lanes, the winner and the
  commit outcome.

Readers pair them by `(chain_index, event_index, attempt_index)`. An unpaired
opening is a genuine finding, not a corrupt file.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from .ledger import Ledger


class EventPhase(str, Enum):
    OPENED = "opened"
    CLOSED = "closed"


@dataclass(frozen=True)
class EventKey:
    tour_index: int
    chain_index: int
    event_index: int
    attempt_index: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (
            self.tour_index,
            self.chain_index,
            self.event_index,
            self.attempt_index,
        )


class EventLog:
    """Append-only, fsynced, and keyed the same way the candidate stream is.

    A thin layer over `Ledger` rather than a second mechanism: one durability
    story for both streams means one place where a crash can lose a write.
    """

    def __init__(self, path: Path | str) -> None:
        self._ledger = Ledger(path, float_digits=7)

    @property
    def path(self) -> Path:
        return self._ledger.path

    def open_event(
        self,
        *,
        key: EventKey,
        growth_moment: Mapping[str, Any],
        chain_context: Mapping[str, Any],
        candidate_pool_size: int,
        seeds: Mapping[str, int],
    ) -> dict[str, Any]:
        """Record that an event has STARTED, before any probing happens."""
        row = {
            "phase": EventPhase.OPENED.value,
            "candidate_id": f"event_{key.event_index}",
            "N": 0,
            "base_context": {
                "tour_index": key.tour_index,
                "chain_index": key.chain_index,
                "event_index": key.event_index,
                **{k: v for k, v in chain_context.items() if k not in
                   {"tour_index", "chain_index", "event_index"}},
            },
            "selection_context": {"attempt_index": key.attempt_index},
            # Named for what it holds. Two of its three sections are not
            # the trigger at all, and a field whose name describes a third of
            # its contents is a small lie that gets expensive after the first
            # tour has written rows under it.
            "growth_moment": dict(growth_moment),
            "candidate_pool_size": int(candidate_pool_size),
            "seeds": dict(seeds),
        }
        self._ledger.append(row)
        return row

    def close_event(
        self,
        *,
        key: EventKey,
        promotion: Iterable[Mapping[str, Any]],
        rescue: Mapping[str, Any] | None,
        reference: Iterable[Mapping[str, Any]],
        null_canary: Mapping[str, Any] | None,
        extreme_horizon: Mapping[str, Any] | None,
        winner: str | None,
        winner_horizon: int | None,
        commit_outcome: str,
        commit_margin: float | None = None,
        flags: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record what the event decided and what the commit gate did with it."""
        row = {
            "phase": EventPhase.CLOSED.value,
            "candidate_id": f"event_{key.event_index}",
            "N": 0,
            "base_context": {
                "tour_index": key.tour_index,
                "chain_index": key.chain_index,
                "event_index": key.event_index,
            },
            "selection_context": {"attempt_index": key.attempt_index},
            "promotion": [dict(plan) for plan in promotion],
            "rescue": dict(rescue) if rescue else None,
            "reference": [dict(entry) for entry in reference],
            "null_canary": dict(null_canary) if null_canary else None,
            "extreme_horizon": dict(extreme_horizon) if extreme_horizon else None,
            "winner": winner,
            "winner_horizon": winner_horizon,
            "commit_outcome": str(commit_outcome),
            "commit_margin": commit_margin,
            "flags": dict(flags or {}),
        }
        self._ledger.append(row)
        return row

    def rows(self) -> list[dict[str, Any]]:
        return list(self._ledger.read_all())

    def closed_events(self) -> list[dict[str, Any]]:
        return [row for row in self.rows() if row.get("phase") == EventPhase.CLOSED.value]

    def unpaired_openings(self) -> list[dict[str, Any]]:
        """Events that started and never closed.

        A genuine finding rather than a corruption: it is what an interrupted
        event looks like, and a resume needs to know which event to re-probe.
        """
        closed = {
            _key_of(row) for row in self.rows()
            if row.get("phase") == EventPhase.CLOSED.value
        }
        return [
            row
            for row in self.rows()
            if row.get("phase") == EventPhase.OPENED.value
            and _key_of(row) not in closed
        ]

    def next_attempt_index(self, *, tour_index: int, chain_index: int, event_index: int) -> int:
        """The attempt index a re-probe of this event must use."""
        highest = -1
        for row in self.rows():
            key = _key_of(row)
            if key[:3] == (tour_index, chain_index, event_index):
                highest = max(highest, key[3])
        return highest + 1


def _key_of(row: Mapping[str, Any]) -> tuple[int, int, int, int]:
    base = row.get("base_context") or {}
    selection = row.get("selection_context") or {}
    return (
        int(base.get("tour_index", -1)),
        int(base.get("chain_index", -1)),
        int(base.get("event_index", -1)),
        int(selection.get("attempt_index", 0)),
    )
