"""The extreme-horizon cohort: frozen, outcome-blind, and never a winner.

Protocol section 4.6. Once per tour, one event's N1000 survivors are probed at
3,000 steps. Three properties, each pinned because the alternative was a real
design that had to be rejected:

* The cohort is stratified over `finite_tail` / `top_finite` / `bottom_finite`
  / `random_finite`, one member each, every one carrying its inclusion
  probability.
* It is a FRESH probe from the base, not a resume from a stored N1000
  checkpoint. Resuming would make this the only horizon in the ladder measured
  on a different footing, and would depend on exactly restoring probe
  optimizer, RNG and data-order state -- a partial restore looks correct while
  silently being a different run.
* It NEVER participates in selection. Its membership deliberately includes
  bottom-stratum candidates, so treating it as a ranking rung would let a
  candidate chosen FOR being bad become the event's winner.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Mapping, Sequence

from .lanes import Lane, LANE_PROBABILITY_ORIGIN
from .row_contract import Horizon

#: The strata of the frozen cohort, in the order they are drawn.
COHORT_STRATA: tuple[str, ...] = (
    "finite_tail",
    "top_finite",
    "bottom_finite",
    "random_finite",
)

#: A probe that did not complete cannot contribute an extreme-horizon member:
#: its N1000 reading is not a survival.
COMPLETED_PROBE_STATUS = "completed"


@dataclass(frozen=True)
class CohortMember:
    candidate_id: str
    stratum: str
    inclusion_probability: float
    stratum_size: int


@dataclass(frozen=True)
class Cohort:
    event_index: int
    members: tuple[CohortMember, ...]
    horizon: Horizon = Horizon.N3000
    resumed: bool = False

    def as_event_block(self) -> dict[str, object]:
        return {
            "horizon": int(self.horizon),
            "event_index": int(self.event_index),
            # Recorded explicitly so nobody has to infer it from the code: a
            # future reader can see that these rows were measured the same way
            # every other rung was.
            "measurement": "fresh_probe_from_base",
            "participates_in_selection": False,
            "members": [
                {
                    "candidate_id": member.candidate_id,
                    "stratum": member.stratum,
                    "inclusion_probability": member.inclusion_probability,
                    "probability_origin": LANE_PROBABILITY_ORIGIN[
                        Lane.EXTREME_HORIZON
                    ].value,
                    "stratum_size": member.stratum_size,
                }
                for member in self.members
            ],
        }


def draw_designated_event(*, tour_index: int, seed: int, event_count: int) -> int:
    """Which event of the tour carries the stage. Drawn at TOUR START.

    Drawn before any outcome exists, and never relocated: across tours the
    extreme-horizon evidence then lands at DIFFERENT chain depths, which is the
    only way it ever covers more than one depth. Fixing it at the last event
    would tie the stage's depth to how the tour ended.
    """
    if event_count < 1:
        raise ValueError(f"event count must be positive, got {event_count}")
    return random.Random(int(seed) + int(tour_index)).randrange(int(event_count))


def select(
    *,
    event_index: int,
    survivors: Sequence[Mapping[str, object]],
    seed: int,
) -> Cohort:
    """Freeze one cohort from an event's N1000 survivors.

    Args:
        survivors: N1000 rows, each carrying `candidate_id`, `probe.probe_status`
            and the raw drop under `features.loss_drop_vs_base_last_window`.
            Rows whose probe did not complete are excluded, and so are rows
            with no measurable drop -- an unmeasurable candidate has no place
            in a stratum defined by where it sits in the ordering.
    """
    finite = [
        row
        for row in survivors
        if ((row.get("probe") or {}).get("probe_status") == COMPLETED_PROBE_STATUS)
        and (row.get("features") or {}).get("loss_drop_vs_base_last_window")
        is not None
    ]
    if not finite:
        return Cohort(event_index=int(event_index), members=())

    ordered = sorted(
        finite,
        key=lambda row: (
            -float(row["features"]["loss_drop_vs_base_last_window"]),
            str(row["candidate_id"]),
        ),
    )
    ids = [str(row["candidate_id"]) for row in ordered]
    rng = random.Random(int(seed))

    pools: dict[str, list[str]] = {
        # The tail of the ordering that still produced a finite reading -- the
        # worst candidates that nonetheless completed.
        "finite_tail": ids[-1:],
        "top_finite": ids[:1],
        "bottom_finite": ids[-1:],
        "random_finite": list(ids),
    }

    members: list[CohortMember] = []
    taken: set[str] = set()
    for stratum in COHORT_STRATA:
        pool = [cid for cid in pools[stratum] if cid not in taken] or [
            cid for cid in ids if cid not in taken
        ]
        if not pool:
            continue
        chosen = rng.choice(pool)
        taken.add(chosen)
        members.append(
            CohortMember(
                candidate_id=chosen,
                stratum=stratum,
                inclusion_probability=1.0 / len(pool),
                stratum_size=len(pool),
            )
        )
    return Cohort(event_index=int(event_index), members=tuple(members))
