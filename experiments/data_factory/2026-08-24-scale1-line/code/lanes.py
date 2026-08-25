"""Lanes, and what an inclusion probability means in each of them.

Protocol section 4.2 (the strata) and section 4.11 (the estimand and the
per-lane probability semantics). The load-bearing rule this module exists to
make unforgeable: a DETERMINISTICALLY chosen candidate carries a null
inclusion probability, never 1.0. Recording 1.0 would let a downstream
weighted estimator silently treat a purposive case-control arm as a
probability sample.
"""
from __future__ import annotations

from enum import Enum


class Lane(str, Enum):
    """The population a row was drawn from."""

    TOP = "top"
    OUTCOME_BLIND_RANDOM = "outcome_blind_random"
    BOTTOM = "bottom"
    QUARANTINE_RESCUE = "quarantine_rescue"
    REFERENCE = "reference"
    NULL_CANARY = "null_canary"
    EXTREME_HORIZON = "extreme_horizon"


class ProbabilityOrigin(str, Enum):
    """How the recorded inclusion probability came about."""

    QUOTA_OVER_ELIGIBLE_POOL = "quota_over_eligible_pool"
    CENSUS_ALL_CANDIDATES = "census_all_candidates"
    DETERMINISTIC_RANK_SELECTION = "deterministic_rank_selection"
    QUOTA_OVER_QUARANTINE_POOL = "quota_over_quarantine_pool"
    FROZEN_STRATUM_DESIGN = "frozen_stratum_design"
    FIXED_BY_PROTOCOL = "fixed_by_protocol"


#: The origin tag each lane must carry (protocol section 4.11).
LANE_PROBABILITY_ORIGIN: dict[Lane, ProbabilityOrigin] = {
    Lane.TOP: ProbabilityOrigin.DETERMINISTIC_RANK_SELECTION,
    Lane.BOTTOM: ProbabilityOrigin.DETERMINISTIC_RANK_SELECTION,
    Lane.OUTCOME_BLIND_RANDOM: ProbabilityOrigin.QUOTA_OVER_ELIGIBLE_POOL,
    Lane.QUARANTINE_RESCUE: ProbabilityOrigin.QUOTA_OVER_QUARANTINE_POOL,
    Lane.EXTREME_HORIZON: ProbabilityOrigin.FROZEN_STRATUM_DESIGN,
    Lane.REFERENCE: ProbabilityOrigin.FIXED_BY_PROTOCOL,
    Lane.NULL_CANARY: ProbabilityOrigin.FIXED_BY_PROTOCOL,
}

#: The one origin that legitimately carries a probability of exactly 1.0.
#: A CENSUS is not a selection: every candidate the generator produced is
#: measured, so membership is certain BY CONSTRUCTION rather than by anyone's
#: choice. That is the opposite of the case the "null, never 1.0" rule guards
#: against -- a purposive rank cut dressed up as a random sample. Recording
#: null here would be its own lie: it would poison the cumulative product of
#: every candidate that later gets sampled (protocol section 4.11), which is
#: exactly what the unbiased lane needs in order to weight anything at all.
CENSUS_ORIGIN: ProbabilityOrigin = ProbabilityOrigin.CENSUS_ALL_CANDIDATES

#: Lanes whose membership is a genuine random draw. ONLY these may carry a
#: numeric inclusion probability, and only `OUTCOME_BLIND_RANDOM` may carry a
#: population claim (protocol H5, section 16.1).
SAMPLED_LANES: frozenset[Lane] = frozenset(
    {Lane.OUTCOME_BLIND_RANDOM, Lane.QUARANTINE_RESCUE, Lane.EXTREME_HORIZON}
)

#: The single lane a population statement may be made from.
UNBIASED_LANE: Lane = Lane.OUTCOME_BLIND_RANDOM


def probability_is_wellformed(
    lane: Lane,
    probability: float | None,
    origin: ProbabilityOrigin | None = None,
) -> tuple[bool, str]:
    """Check one recorded probability against its pinned form.

    The ORIGIN decides, not the lane alone: one lane can appear both as a
    census (the N50 screen measures everyone) and as a rank cut (every rung
    below it takes a head or a tail). Passing the origin is what keeps those
    two apart; omitting it falls back to the lane's default origin.

    Returns `(ok, reason)`. The event validator (protocol section 4.12)
    raises on any row this rejects.
    """
    resolved = origin if origin is not None else LANE_PROBABILITY_ORIGIN[lane]
    if resolved is CENSUS_ORIGIN:
        if probability is None or float(probability) != 1.0:
            return False, (
                "a census measures every candidate, so its inclusion "
                f"probability is exactly 1.0, got {probability!r}"
            )
        return True, ""
    if lane in SAMPLED_LANES:
        if probability is None:
            return False, f"lane {lane.value} is sampled and requires a probability"
        if not isinstance(probability, (int, float)) or isinstance(probability, bool):
            return False, f"lane {lane.value} probability must be numeric"
        if not 0.0 < float(probability) <= 1.0:
            return False, (
                f"lane {lane.value} probability must lie in (0, 1], "
                f"got {probability!r}"
            )
        return True, ""
    if probability is not None:
        return False, (
            f"lane {lane.value} is not a probability sample; its inclusion "
            f"probability must be null, got {probability!r} "
            "(1.0 here would misrepresent a purposive arm as a random draw)"
        )
    return True, ""
