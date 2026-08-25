"""Who advances to the next horizon, and why -- with nothing dropped silently.

Protocol sections 4.2, 4.3, 4.7 and 4.11. The policy is pre-registered and is
never tuned to the data that comes back. Four properties it must have, each of
which was a defect somewhere before it was a rule here:

* **Quotas are CAPS.** An under-filled stratum takes its whole eligible pool,
  records a shortfall, and NEVER borrows from another stratum. Reallocating
  would let an unhealthy event silently change the top/random/bottom ratio,
  which is the exact bias the strata exist to prevent.
* **The blind draw happens BEFORE the deeper outcome is observed**, from the
  health-passed pool of the PREVIOUS horizon. It is unbiased conditional on
  health, and the report header must say so.
* **Nothing is silently dropped.** A candidate that was rank-eligible but lost
  its slot to the diversity cap is recorded as displaced, with the signature
  that displaced it. "Did not advance" and "was capped out" are different
  facts.
* **`top` and `bottom` are the two ends of the SAME ordering**, and both carry
  a null inclusion probability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Mapping, Sequence

from .lanes import CENSUS_ORIGIN, LANE_PROBABILITY_ORIGIN, Lane
from .preregistration import (
    DIVERSITY_CAP,
    FIXED_QUOTA_HORIZONS,
    POOL_FLOOR,
    POOL_SIZE,
    RUNG_BY_HORIZON,
    SHORTFALL_FRACTIONS,
)
from .row_contract import Horizon
from .sampling import Draw, DrawLedger, deterministic_rank_draw, seeded_uniform_draw


@dataclass(frozen=True)
class Attrition:
    """One candidate that did not advance, and the reason it did not."""

    candidate_id: str
    reason: str
    detail: str = ""


@dataclass
class PromotionPlan:
    """One horizon's realised promotion, with its whole ledger."""

    horizon: Horizon
    ledger: DrawLedger
    attrition: list[Attrition] = field(default_factory=list)
    displaced: list[Attrition] = field(default_factory=list)
    candidate_pool_size: int = 0
    degraded_pool: bool = False
    quotas: Mapping[Lane, int] = field(default_factory=dict)

    @property
    def promoted(self) -> tuple[str, ...]:
        return self.ledger.all_members()

    def draw_for(self, candidate_id: str) -> Draw | None:
        for draw in self.ledger.draws:
            if candidate_id in draw.members:
                return draw
        return None

    @property
    def total_shortfall(self) -> int:
        return sum(draw.shortfall for draw in self.ledger.draws)

    def as_event_block(self) -> dict[str, object]:
        """The promotion ledger as the event row carries it."""
        return {
            "horizon": int(self.horizon),
            "candidate_pool_size": int(self.candidate_pool_size),
            "degraded_pool": bool(self.degraded_pool),
            "quotas": {lane.value: int(q) for lane, q in self.quotas.items()},
            "strata": [
                {
                    "lane": draw.lane.value,
                    "members": list(draw.members),
                    "eligible_pool_size": draw.eligible_pool_size,
                    "quota": draw.quota,
                    "inclusion_probability": draw.inclusion_probability,
                    "probability_origin": draw.probability_origin.value,
                    "stratum_shortfall": draw.shortfall,
                }
                for draw in self.ledger.draws
            ],
            "attrition": [
                {"candidate_id": a.candidate_id, "reason": a.reason, "detail": a.detail}
                for a in self.attrition
            ],
            "diversity_cap_displaced": [
                {"candidate_id": a.candidate_id, "reason": a.reason, "detail": a.detail}
                for a in self.displaced
            ],
        }


def quotas_for(horizon: Horizon, *, candidate_pool_size: int) -> dict[Lane, int]:
    """The pre-registered quota for each ranked stratum at one horizon.

    At the full pool these are the table's own numbers. When the pool is short
    they scale by THIS line's pre-registered fractions -- not the historical
    helper's, which is the deviation protocol section 4.3 exists to protect.
    N1000 is fixed rather than fractional.
    """
    rung = RUNG_BY_HORIZON.get(horizon)
    if rung is None:
        raise ValueError(f"{horizon} is not a ranking rung")
    pool = int(candidate_pool_size)
    ranked_lanes = (Lane.TOP, Lane.OUTCOME_BLIND_RANDOM, Lane.BOTTOM)
    full = {lane: rung.quota_for(lane) for lane in ranked_lanes}
    # The trigger is a SHORT GENERATED POOL, not a small eligible set. The
    # quotas were pre-registered against a pool of POOL_SIZE; when the
    # generator returns fewer unique budget-valid candidates than that, the
    # strata scale against the actual pool. A stratum that is merely thin on
    # eligible candidates keeps its full quota and records a shortfall
    # instead -- those are different situations and the ledger must be able
    # to tell them apart.
    if pool >= POOL_SIZE or horizon in FIXED_QUOTA_HORIZONS:
        return full
    fractions = SHORTFALL_FRACTIONS.get(horizon)
    if fractions is None:
        return full
    return {lane: int(ceil(fractions[lane] * pool)) for lane in ranked_lanes}


def plan_screen(
    *,
    candidates: Sequence[str],
    candidate_pool_size: int,
) -> PromotionPlan:
    """The N50 screen: everyone is probed, so there is nothing to select.

    Deliberately NOT `plan_promotion` with a large quota. Two things would go
    wrong if it were:

    * the DIVERSITY CAP would apply. The cap exists so one architecture family
      cannot consume the deep-label budget -- at the screen there is no budget
      to consume, every candidate is probed anyway, and applying the cap would
      silently drop most of a pool that shares a signature.
    * the screen would look like a ranked selection in the ledger, when in
      fact nothing was selected.

    The lane is `top` because that is what the pre-registered table calls the
    screen's population ("everyone"). The inclusion probability is 1.0 with a
    CENSUS origin, and that 1.0 is not the forbidden one: the rule against
    recording 1.0 exists so a purposive rank cut cannot pose as a probability
    sample, and a census is the opposite of a purposive cut -- nobody was
    chosen, everybody was measured.

    Recording null here would be the actual error, and it was the original
    one: null propagates through `cumulative_probability`, so every candidate
    sampled at a later rung inherited a null cumulative and the unbiased lane
    could not weight anything at all. A stage that includes everyone
    contributes a factor of exactly 1 to that product.
    """
    order = list(candidates)
    if len(set(order)) != len(order):
        raise ValueError("the screen pool contains duplicate candidate ids")
    ledger = DrawLedger()
    ledger.add(
        Draw(
            lane=Lane.TOP,
            members=tuple(order),
            eligible_pool_size=len(order),
            quota=len(order),
            inclusion_probability=1.0,
            probability_origin=CENSUS_ORIGIN,
            shortfall=0,
        )
    )
    return PromotionPlan(
        horizon=Horizon.N50,
        ledger=ledger,
        candidate_pool_size=int(candidate_pool_size),
        degraded_pool=int(candidate_pool_size) < POOL_FLOOR,
        quotas={Lane.TOP: len(order)},
    )


def plan_promotion(
    *,
    horizon: Horizon,
    ranked: Sequence[str],
    eligible_for_blind_draw: Sequence[str],
    signatures: Mapping[str, str],
    seed: int,
    candidate_pool_size: int,
    attrition: Sequence[Attrition] = (),
) -> PromotionPlan:
    """Build one horizon's promotion.

    Args:
        horizon: the ranking rung being planned.
        ranked: the health-passed candidates of the PREVIOUS horizon, ordered
            best-first by raw drop. `top` takes the head and `bottom` the tail
            of this one ordering.
        eligible_for_blind_draw: the health-passed pool the unbiased lane is
            drawn from, BEFORE this horizon's outcome exists. Normally the same
            population as `ranked`; passed separately so the caller cannot
            accidentally draw from a set that already reflects the outcome.
        signatures: candidate id -> attention signature, for the diversity cap.
        seed: the recorded draw seed for this horizon.
        candidate_pool_size: the size of the event's generated pool.
        attrition: candidates already lost before this horizon (quarantine,
            hard flags), carried into the ledger so nothing vanishes.
    """
    quotas = quotas_for(horizon, candidate_pool_size=candidate_pool_size)
    ledger = DrawLedger()
    displaced: list[Attrition] = []

    top_draw, top_displaced = _capped_rank_draw(
        lane=Lane.TOP, ranked=ranked, quota=quotas[Lane.TOP], signatures=signatures
    )
    ledger.add(top_draw)
    displaced.extend(top_displaced)

    # The blind draw excludes whatever the deterministic lanes already took, so
    # a candidate is never counted twice with two different probabilities.
    taken = set(top_draw.members)
    bottom_draw, bottom_displaced = _capped_rank_draw(
        lane=Lane.BOTTOM,
        ranked=[c for c in ranked if c not in taken],
        quota=quotas[Lane.BOTTOM],
        signatures=signatures,
    )
    taken |= set(bottom_draw.members)

    blind_pool = [c for c in eligible_for_blind_draw if c not in taken]
    blind_draw = seeded_uniform_draw(
        lane=Lane.OUTCOME_BLIND_RANDOM,
        eligible=blind_pool,
        quota=quotas[Lane.OUTCOME_BLIND_RANDOM],
        seed=int(seed),
    )
    ledger.add(blind_draw)
    ledger.add(bottom_draw)
    displaced.extend(bottom_displaced)

    return PromotionPlan(
        horizon=horizon,
        ledger=ledger,
        attrition=list(attrition),
        displaced=displaced,
        candidate_pool_size=int(candidate_pool_size),
        degraded_pool=int(candidate_pool_size) < POOL_FLOOR,
        quotas=quotas,
    )


def _capped_rank_draw(
    *,
    lane: Lane,
    ranked: Sequence[str],
    quota: int,
    signatures: Mapping[str, str],
) -> tuple[Draw, list[Attrition]]:
    """Take a rank-ordered stratum, honouring the diversity cap.

    Walked in rank order so the cap removes the LOWEST-ranked member of an
    over-represented family, not an arbitrary one. Everything the cap removes
    is recorded as displaced with the signature responsible.
    """
    order = list(ranked) if lane is Lane.TOP else list(reversed(list(ranked)))
    chosen: list[str] = []
    displaced: list[Attrition] = []
    used: dict[str, int] = {}
    for candidate in order:
        if len(chosen) >= int(quota):
            break
        signature = str(signatures.get(candidate, "unknown"))
        if used.get(signature, 0) >= DIVERSITY_CAP:
            displaced.append(
                Attrition(
                    candidate_id=candidate,
                    reason="diversity_cap_displaced",
                    detail=(
                        f"signature {signature} already holds {DIVERSITY_CAP} "
                        f"slots in the {lane.value} stratum"
                    ),
                )
            )
            continue
        chosen.append(candidate)
        used[signature] = used.get(signature, 0) + 1

    # Report the draw against the ordering the caller passed, so `top` reads as
    # the head and `bottom` as the tail regardless of the walk direction.
    members = tuple(chosen) if lane is Lane.TOP else tuple(reversed(chosen))
    base = deterministic_rank_draw(lane=lane, ranked=ranked, quota=quota)
    return (
        Draw(
            lane=lane,
            members=members,
            eligible_pool_size=base.eligible_pool_size,
            quota=base.quota,
            inclusion_probability=None,
            probability_origin=base.probability_origin,
            shortfall=max(0, int(quota) - len(members)),
        ),
        displaced,
    )


def plan_rescue(
    *,
    quarantined: Sequence[str],
    quota: int,
    seed: int,
) -> Draw:
    """The rescue lane's capped seeded draw.

    ADDITIVE by construction: it never occupies a stratum slot and never
    displaces a ranked candidate. It samples a population no other lane
    touches -- candidates that were shocked and recovered -- which is why it
    survived a council vote to retire it.
    """
    return seeded_uniform_draw(
        lane=Lane.QUARANTINE_RESCUE,
        eligible=quarantined,
        quota=int(quota),
        seed=int(seed),
    )
