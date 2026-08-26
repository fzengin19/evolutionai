"""The extreme-horizon cohort: frozen, outcome-blind, and never a winner.

Protocol section 4.6. Once per tour, one event's N1000 survivors are probed at
3,000 steps. Three properties, each pinned because the alternative was a real
design that had to be rejected:

* The cohort is stratified over `top_finite` / `middle_finite` /
  `bottom_finite` / `random_finite`, one member each, every one carrying its
  inclusion probability. The three named bands are DISJOINT THIRDS of the
  N1000 ordering and the fourth is the whole of it -- see `_stratum_pools`
  for why each of those is a band rather than a single candidate.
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
from .row_contract import COMPLETED_PROBE_STATUS, Horizon

#: The strata of the frozen cohort, in the order they are drawn.
#:
#: The protocol's original fourth name was `finite_tail`, which said nothing
#: the other three did not already say -- and the first implementation gave it
#: the same pool as `bottom_finite`, so the design had four names and three
#: populations. It is `middle_finite` here: the BODY of the ordering. Without
#: it the cohort only ever sees the two extremes, and a rank correlation
#: estimated from extremes alone is inflated -- which is precisely the
#: question this stage exists to answer honestly.
#:
#: `random_finite` is drawn FIRST, and that order is load-bearing. It is the
#: cohort's unbiased anchor, so it must be uniform over the WHOLE finite set;
#: drawing it last, after the three bands had removed their picks, would leave
#: it uniform over whatever was left -- a different population than the one its
#: recorded probability claims.
COHORT_STRATA: tuple[str, ...] = (
    "random_finite",
    "top_finite",
    "middle_finite",
    "bottom_finite",
)

# A probe that did not complete cannot contribute an extreme-horizon member:
# its N1000 reading is not a survival. The status string itself is the ROW
# CONTRACT's -- read, not restated, so this filter and the contract's own
# not-measurable rule can never come to disagree about what "completed" is.


@dataclass(frozen=True)
class CohortMember:
    candidate_id: str
    stratum: str
    inclusion_probability: float
    stratum_size: int
    #: True when the band had exactly one eligible candidate, so the "draw"
    #: had no choice to make. The probability is then honestly 1.0, but an
    #: analysis that treats it as a random sample of a band is treating a
    #: single fixed candidate as one -- so the fact is recorded, not inferred.
    degenerate: bool = False


@dataclass(frozen=True)
class Cohort:
    event_index: int
    members: tuple[CohortMember, ...]
    horizon: Horizon = Horizon.N3000
    resumed: bool = False
    #: Strata the ordering could not fill. Empty in the normal case; recorded
    #: rather than silently absent so a thin event is visible in the data.
    unfilled_strata: tuple[str, ...] = ()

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
                    "degenerate_stratum": member.degenerate,
                }
                for member in self.members
            ],
            "unfilled_strata": list(self.unfilled_strata),
        }


def _stratum_pools(ids):
    """Split the N1000 ordering into the four pre-registered pools.

    Every pool holds MORE THAN ONE candidate wherever the ordering allows it,
    and that is the load-bearing property. The first implementation used
    single-candidate pools (`ids[:1]`, `ids[-1:]`), which made two of the four
    strata literally the same population and reduced every "draw" to the one
    candidate it could possibly pick. A band restores the draw, so the
    recorded probability is a probability rather than a formality.

    The bands are thirds because the N1000 pool is small (six candidates by
    pre-registration): thirds give two candidates per band, the smallest split
    that still leaves something to choose between. A short ordering degrades by
    OVERLAPPING rather than emptying -- an overlapping band is still an honest
    draw from the region it names, while an empty one would drop a stratum.
    """
    order = list(ids)
    n = len(order)
    band = max(1, n // 3)
    middle = order[band : n - band]
    return {
        "top_finite": order[:band],
        # No `or order` fallback. A short ordering leaves the middle band
        # EMPTY, and an empty band is recorded unfilled -- the earlier
        # fallback silently handed it the whole set while keeping the
        # `middle_finite` label, which is the same lie as refilling an
        # exhausted band from everyone. Disjointness is what the protocol
        # pins, so it holds at every pool size or the band goes unfilled.
        "middle_finite": middle,
        "bottom_finite": order[n - band :] if n > band else [],
        "random_finite": order,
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

    pools = _stratum_pools(ids)

    members: list[CohortMember] = []
    unfilled: list[str] = []
    taken: set[str] = set()
    for stratum in COHORT_STRATA:
        band = pools[stratum]
        # The DRAW excludes what earlier strata already took, so the cohort
        # holds four distinct candidates. The RECORDED probability is the
        # unconditional one, 1 / |band|, because that is what protocol
        # section 4.11 defines ("quota / stratum size") and because it is
        # exactly right: marginalising over the anchor's pick,
        #   P(c drawn into band B) = (1 - |B|/n)/|B| + ((|B|-1)/n)/(|B|-1)
        #                          = 1/|B|,
        # independent of whether the anchor landed inside B. Recording
        # 1/(|B|-1) -- the conditional value, which the first version wrote
        # -- would overstate the weight of a third of the cohort.
        pool = [cid for cid in band if cid not in taken]
        if not pool:
            # No fallback to the full set. Filling a `bottom_finite` slot from
            # everyone and still labelling it `bottom_finite` would put a lie
            # in the stratum column, and the stratum column is the whole
            # instrument. An unfilled stratum is recorded as unfilled (H4).
            unfilled.append(stratum)
            continue
        chosen = rng.choice(pool)
        taken.add(chosen)
        members.append(
            CohortMember(
                candidate_id=chosen,
                stratum=stratum,
                inclusion_probability=1.0 / len(band),
                stratum_size=len(band),
                degenerate=len(band) == 1,
            )
        )
    return Cohort(
        event_index=int(event_index),
        members=tuple(members),
        unfilled_strata=tuple(unfilled),
    )
