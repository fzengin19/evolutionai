"""Picking a tour back up without letting the record drift.

Protocol sections 9.5 and 10. One rule decides everything else here:

**Promotion membership is always RECOMPUTED from the logged rows, never
trusted from a cached plan.** An in-memory plan is exactly what a crash
destroys, and a plan reconstructed from a seed alone would silently disagree
with the rows already on disk if anything about the eligible pool differed. So
the rows are the authority: what a resume rebuilds is what was actually
written.

A resumed event RE-PROBES and appends a new attempt rather than overwriting.
Readers take the last attempt; the superseded ones stay on disk and are
reported. That way a resume is visible in the data instead of erasing its own
evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .lanes import Lane
from .ledger import Ledger, key_of
from .tour_governor import TourGovernor, from_event_log


@dataclass
class ResumeState:
    """What a resume found on disk."""

    committed_growths: int
    events_completed: int
    rollbacks: int
    interrupted_event: int | None
    next_attempt_index: int
    membership: dict[int, dict[str, tuple[str, ...]]] = field(default_factory=dict)

    def lane_members(self, *, horizon: int, lane: Lane) -> tuple[str, ...]:
        return self.membership.get(int(horizon), {}).get(lane.value, ())

    def as_dict(self) -> dict[str, Any]:
        return {
            "committed_growths": self.committed_growths,
            "events_completed": self.events_completed,
            "rollbacks": self.rollbacks,
            "interrupted_event": self.interrupted_event,
            "next_attempt_index": self.next_attempt_index,
            "membership": {
                str(horizon): {lane: list(members) for lane, members in lanes.items()}
                for horizon, lanes in self.membership.items()
            },
        }


def recompute_membership(
    rows: Sequence[Mapping[str, Any]],
    *,
    event_index: int,
) -> dict[int, dict[str, tuple[str, ...]]]:
    """Rebuild one event's promotion membership from the rows it wrote.

    Reads the LAST attempt of each cell, so a re-probed candidate contributes
    once. Membership is derived from what each row says about itself -- its
    lane and its horizon -- rather than from any stored plan, which is what
    makes the reconstruction drift-free.
    """
    latest: dict[tuple, Mapping[str, Any]] = {}
    for row in rows:
        base = row.get("base_context") or {}
        if int(base.get("event_index", -1)) != int(event_index):
            continue
        try:
            key = key_of(row)
        except ValueError:
            continue
        latest[key.cell] = row

    membership: dict[int, dict[str, list[str]]] = {}
    for row in latest.values():
        selection = row.get("selection_context") or {}
        lane = selection.get("lane")
        horizon = int(row.get("N", 0))
        if lane is None:
            continue
        membership.setdefault(horizon, {}).setdefault(str(lane), []).append(
            str(row["candidate_id"])
        )

    # Sorted so a reconstruction is order-stable regardless of write order --
    # two resumes of the same log must produce the same membership.
    return {
        horizon: {
            lane: tuple(sorted(members)) for lane, members in sorted(lanes.items())
        }
        for horizon, lanes in sorted(membership.items())
    }


def inspect(
    *,
    candidate_ledger: Ledger,
    event_rows: Sequence[Mapping[str, Any]],
    unpaired_openings: Sequence[Mapping[str, Any]],
) -> ResumeState:
    """Everything a resume needs, read from disk only."""
    governor: TourGovernor = from_event_log(event_rows)

    interrupted: int | None = None
    if unpaired_openings:
        interrupted = max(
            int((row.get("base_context") or {}).get("event_index", -1))
            for row in unpaired_openings
        )

    rows = list(candidate_ledger.read_all())
    membership: dict[int, dict[str, tuple[str, ...]]] = {}
    next_attempt = 0
    if interrupted is not None:
        membership = recompute_membership(rows, event_index=interrupted)
        next_attempt = 1 + max(
            (
                key_of(row).attempt_index
                for row in rows
                if int((row.get("base_context") or {}).get("event_index", -1))
                == interrupted
            ),
            default=-1,
        )

    return ResumeState(
        committed_growths=governor.commits,
        events_completed=governor.events,
        rollbacks=governor.rollbacks,
        interrupted_event=interrupted,
        next_attempt_index=next_attempt,
        membership=membership,
    )


def membership_matches(
    reconstructed: Mapping[int, Mapping[str, Sequence[str]]],
    original: Mapping[int, Mapping[str, Sequence[str]]],
) -> tuple[bool, str]:
    """Compare a reconstruction against the plan that produced the rows.

    Used by the integrity report and by the phase-B test that simulates a
    crash. A mismatch is a defect in the reconstruction, not a fact about the
    run, so it is reported as one.
    """
    for horizon in sorted(set(reconstructed) | set(original)):
        left = {k: tuple(sorted(v)) for k, v in (reconstructed.get(horizon) or {}).items()}
        right = {k: tuple(sorted(v)) for k, v in (original.get(horizon) or {}).items()}
        if left != right:
            return False, (
                f"membership at N={horizon} differs: reconstructed {left}, "
                f"original {right}"
            )
    return True, ""
