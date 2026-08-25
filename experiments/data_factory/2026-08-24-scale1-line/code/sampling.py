"""Seeded draws that record what they are a probability OF.

Protocol sections 4.2, 4.3 and 4.11. Two properties this module is written to
guarantee, both of which are tested against a frozen, independently stated
expectation rather than against itself:

1. Every member of a sampled lane is drawn uniformly WITHOUT replacement from
   the eligible pool, so its inclusion probability really is
   `quota / eligible_pool_size`.
2. A stratum quota is a CAP. When the eligible pool is smaller than the quota
   the stratum takes the whole pool, records a shortfall, and NEVER borrows
   from another stratum (protocol section 4.3).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Sequence

from .lanes import Lane, ProbabilityOrigin, LANE_PROBABILITY_ORIGIN


@dataclass(frozen=True)
class Draw:
    """One lane's realised membership, with the ledger fields it must carry."""

    lane: Lane
    members: tuple[str, ...]
    eligible_pool_size: int
    quota: int
    inclusion_probability: float | None
    probability_origin: ProbabilityOrigin
    shortfall: int = 0

    @property
    def has_shortfall(self) -> bool:
        return self.shortfall > 0


@dataclass
class DrawLedger:
    """Accumulates the draws of one horizon so the event row can carry them."""

    draws: list[Draw] = field(default_factory=list)

    def add(self, draw: Draw) -> Draw:
        self.draws.append(draw)
        return draw

    def members_of(self, lane: Lane) -> tuple[str, ...]:
        for draw in self.draws:
            if draw.lane is lane:
                return draw.members
        return ()

    def all_members(self) -> tuple[str, ...]:
        seen: list[str] = []
        for draw in self.draws:
            for member in draw.members:
                if member not in seen:
                    seen.append(member)
        return tuple(seen)


def seeded_uniform_draw(
    *,
    lane: Lane,
    eligible: Sequence[str],
    quota: int,
    seed: int,
) -> Draw:
    """Draw `quota` members uniformly without replacement from `eligible`.

    The draw is a pure function of `seed` and the ORDER of `eligible`, so a
    replay reproduces it exactly. The caller is responsible for passing an
    eligible sequence in a deterministic order (the generation order, which is
    itself a function of the recorded generator seed).

    The recorded probability is `k / n` where `k` is the number actually taken
    and `n` the eligible pool size -- the true marginal inclusion probability
    of a uniform draw without replacement. When the pool is short, `k < quota`
    and the difference is recorded as a shortfall rather than reallocated.
    """
    if quota < 0:
        raise ValueError(f"quota must be non-negative, got {quota}")
    pool = list(eligible)
    if len(set(pool)) != len(pool):
        raise ValueError("eligible pool contains duplicate candidate ids")
    n = len(pool)
    take = min(int(quota), n)
    rng = random.Random(int(seed))
    members = tuple(sorted(rng.sample(pool, take), key=pool.index)) if take else ()
    probability = (take / n) if (n > 0 and take > 0) else None
    return Draw(
        lane=lane,
        members=members,
        eligible_pool_size=n,
        quota=int(quota),
        inclusion_probability=probability,
        probability_origin=LANE_PROBABILITY_ORIGIN[lane],
        shortfall=max(0, int(quota) - take),
    )


def deterministic_rank_draw(
    *,
    lane: Lane,
    ranked: Sequence[str],
    quota: int,
) -> Draw:
    """Take the `quota` extreme members of an existing ranking.

    `ranked` must already be ordered best-first. `Lane.TOP` takes the head,
    `Lane.BOTTOM` the tail -- the two ends of the SAME ordering (protocol
    section 4.4). The inclusion probability is null, not 1.0: this is a
    purposive selection and no weighting scheme recovers a population
    estimand from it (protocol section 4.11).
    """
    if lane not in (Lane.TOP, Lane.BOTTOM):
        raise ValueError(f"deterministic_rank_draw is for top/bottom, not {lane}")
    if quota < 0:
        raise ValueError(f"quota must be non-negative, got {quota}")
    order = list(ranked)
    if len(set(order)) != len(order):
        raise ValueError("ranked sequence contains duplicate candidate ids")
    n = len(order)
    take = min(int(quota), n)
    members = tuple(order[:take]) if lane is Lane.TOP else tuple(order[n - take:])
    return Draw(
        lane=lane,
        members=members,
        eligible_pool_size=n,
        quota=int(quota),
        inclusion_probability=None,
        probability_origin=LANE_PROBABILITY_ORIGIN[lane],
        shortfall=max(0, int(quota) - take),
    )


def cumulative_probability(chain: Sequence[float | None]) -> float | None:
    """Compound a candidate's per-stage probabilities along its promotion chain.

    A candidate at N400 was already sampled into N125, so its per-stage
    probability is not its overall one. Only the cumulative value may be used
    to weight (protocol section 4.11). A null anywhere in the chain -- a
    deterministic stage -- makes the whole chain unweightable, and the answer
    is null rather than a silently dropped factor.
    """
    product = 1.0
    for stage in chain:
        if stage is None:
            return None
        value = float(stage)
        # An out-of-range factor would silently rescale every weighted
        # estimate that consumes this field, and nothing downstream re-checks
        # it. NaN is caught by the same comparison, which it always fails.
        if not 0.0 < value <= 1.0:
            raise ValueError(
                f"a stage probability must lie in (0, 1], got {stage!r}"
            )
        product *= value
    return product
