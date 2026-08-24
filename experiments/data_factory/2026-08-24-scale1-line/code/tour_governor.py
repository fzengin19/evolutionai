"""Counting COMMITS, not attempts -- and stopping at a round boundary.

Protocol section 8.2. The engine's own counter counts event-log ENTRIES, which
means attempts. A tour that targets fifteen COMMITTED growths cannot be stopped
by that counter: a run with rollbacks would stop early, and the deeper part of
the chain -- the part the tour exists to reach -- would never be measured.

So this governor tails the event log, counts entries whose outcome is
`committed`, and requests a graceful stop when the target is reached. Two
consequences are stated here rather than discovered later:

* the stop sentinel is read BETWEEN rounds, so an in-flight campaign always
  finishes. A tour can therefore collect ONE extra event's worth of data after
  its fifteenth commit. That data is KEPT -- it was measured honestly -- and
  the tour row records the commit count and the event count separately so the
  two are never conflated.
* a target-reached stop is distinguishable from a human stop and from a
  rollback-loop seal, because "why did this tour end" is one of the questions
  a partial tour's data must be able to answer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping, Sequence

from .preregistration import (
    COMMITTED_GROWTHS_PER_TOUR,
    CONSECUTIVE_ROLLBACKS_THAT_SEAL_A_TOUR,
)


class CommitOutcome(str, Enum):
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"


class StopReason(str, Enum):
    """Why a tour ended. Every one of these is a FIRST-CLASS outcome: a partial
    tour is valid data, sealed with its reason, never discarded."""

    TARGET_REACHED = "target_reached"
    ROLLBACK_LOOP = "rollback_loop"
    OPERATOR_STOP = "operator_stop"
    ROUND_CAP = "round_cap"
    HEALTH_HOLD = "health_hold"
    INFRASTRUCTURE_FAULT = "infrastructure_fault"
    INTEGRITY_HALT = "integrity_halt"


@dataclass
class TourGovernor:
    """Tracks a tour's commits and decides when it should stop.

    No clock appears anywhere in this class. Under protocol H1 there is no
    time budget, so a governor that could end a tour on elapsed time would be
    wrong by construction.
    """

    target_commits: int = COMMITTED_GROWTHS_PER_TOUR
    rollback_loop_limit: int = CONSECUTIVE_ROLLBACKS_THAT_SEAL_A_TOUR
    commits: int = 0
    events: int = 0
    rollbacks: int = 0
    consecutive_rollbacks: int = 0
    stop_reason: StopReason | None = None
    _outcomes: list[str] = field(default_factory=list)

    def record(self, outcome: CommitOutcome | str) -> None:
        """Record one event's outcome."""
        value = CommitOutcome(outcome)
        self.events += 1
        self._outcomes.append(value.value)
        if value is CommitOutcome.COMMITTED:
            self.commits += 1
            self.consecutive_rollbacks = 0
        else:
            self.rollbacks += 1
            self.consecutive_rollbacks += 1

        if self.stop_reason is None:
            if self.consecutive_rollbacks >= self.rollback_loop_limit:
                # Repeated rollback means the chain is in a state where nothing
                # admissible helps; further events produce near-duplicate data.
                self.stop_reason = StopReason.ROLLBACK_LOOP
            elif self.commits >= self.target_commits:
                self.stop_reason = StopReason.TARGET_REACHED

    def request_stop(self, reason: StopReason) -> None:
        """An external stop -- an operator, a fault, an integrity halt.

        The FIRST reason wins. A tour that hit its target and was then also
        stopped by hand is a tour that reached its target.
        """
        if self.stop_reason is None:
            self.stop_reason = StopReason(reason)

    @property
    def should_stop(self) -> bool:
        """Read BETWEEN rounds. An in-flight campaign always finishes."""
        return self.stop_reason is not None

    @property
    def collected_beyond_target(self) -> int:
        """Events measured after the target was reached.

        Expected to be zero or one, and kept either way: the sentinel is read
        at a round boundary, so one extra event can complete. Recording the
        number makes that visible instead of surprising.
        """
        if self.commits <= self.target_commits:
            return 0
        return self.commits - self.target_commits

    def seal(self) -> dict[str, object]:
        """The tour row's accounting.

        Commit count and event count are recorded SEPARATELY and are never
        conflated -- conflating them is the defect this whole module exists to
        avoid.
        """
        return {
            "committed_growths": int(self.commits),
            "events": int(self.events),
            "rollbacks": int(self.rollbacks),
            "target_commits": int(self.target_commits),
            "stop_reason": (
                self.stop_reason.value if self.stop_reason else None
            ),
            "reached_target": self.commits >= self.target_commits,
            "events_beyond_target": self.collected_beyond_target,
            "outcomes": list(self._outcomes),
        }


def from_event_log(
    entries: Iterable[Mapping[str, object]],
    *,
    target_commits: int = COMMITTED_GROWTHS_PER_TOUR,
) -> TourGovernor:
    """Rebuild a governor by tailing an event log.

    Recomputed from what is ON DISK rather than trusted from memory, which is
    what makes a resume drift-free: an in-memory counter is exactly what a
    crash destroys.
    """
    governor = TourGovernor(target_commits=target_commits)
    for entry in entries:
        outcome = entry.get("commit_outcome")
        if outcome in {member.value for member in CommitOutcome}:
            governor.record(str(outcome))
    return governor


def stop_flag(governor: TourGovernor) -> object:
    """A zero-argument predicate for the growth controller's `run(stop_flag=)`.

    The engine's own seam. The line drives the controller through the hook it
    already exposes rather than reaching into it.
    """

    def _flag() -> bool:
        return governor.should_stop

    return _flag
