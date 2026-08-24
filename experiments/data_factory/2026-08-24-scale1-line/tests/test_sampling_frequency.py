"""Do the seeded draws actually realise the probabilities they record?

Protocol phase B-0. The draw is replayed thousands of times over a small
universe and the empirical inclusion frequency is compared against an
INDEPENDENTLY WRITTEN oracle -- a second statement of what the probability
should be, derived from the definition of a uniform draw without replacement
rather than from the implementation. A test that recomputed the expectation
the same way the code does would pass by agreeing with itself.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

from scale1_line.lanes import Lane, ProbabilityOrigin, probability_is_wellformed
from scale1_line.sampling import (
    Draw,
    cumulative_probability,
    deterministic_rank_draw,
    seeded_uniform_draw,
)

TRIALS = 4_000
#: A uniform draw of k from n gives each member marginal probability k/n. The
#: standard error of an estimate of p over `TRIALS` draws is
#: sqrt(p(1-p)/TRIALS) <= 0.5/sqrt(TRIALS) ~ 0.0079 here, so a four-sigma band
#: is comfortably under 0.04. The band is stated rather than tuned.
TOLERANCE = 0.04


def _oracle_probability(pool_size: int, quota: int) -> Fraction:
    """Independently stated expectation.

    Derived from the definition, not from the implementation: in a uniform
    draw of k distinct members from n, the number of subsets containing a
    given member is C(n-1, k-1) out of C(n, k), which reduces to k/n. Written
    with exact arithmetic so the oracle carries no floating-point opinion.
    """
    k = min(int(quota), int(pool_size))
    if pool_size <= 0 or k <= 0:
        return Fraction(0)
    return Fraction(k, int(pool_size))


@pytest.mark.parametrize(
    ("pool_size", "quota"),
    [(10, 1), (10, 3), (10, 7), (10, 10), (17, 4), (17, 12), (20, 5)],
)
def test_empirical_inclusion_frequency_matches_the_oracle(pool_size, quota):
    pool = [f"cand_{index:03d}" for index in range(pool_size)]
    expected = float(_oracle_probability(pool_size, quota))

    counts = {candidate: 0 for candidate in pool}
    for seed in range(TRIALS):
        draw = seeded_uniform_draw(
            lane=Lane.OUTCOME_BLIND_RANDOM, eligible=pool, quota=quota, seed=seed
        )
        assert len(draw.members) == min(quota, pool_size)
        assert len(set(draw.members)) == len(draw.members)
        for member in draw.members:
            counts[member] += 1

    for candidate, count in counts.items():
        empirical = count / TRIALS
        assert abs(empirical - expected) < TOLERANCE, (
            f"{candidate}: empirical inclusion {empirical:.4f} deviates from "
            f"the oracle's {expected:.4f} by more than {TOLERANCE}"
        )


@pytest.mark.parametrize(
    ("pool_size", "quota"), [(10, 1), (10, 3), (10, 10), (17, 4), (20, 5)]
)
def test_recorded_probability_equals_the_oracle(pool_size, quota):
    """The number written into the ledger is the one the oracle predicts."""
    pool = [f"cand_{index:03d}" for index in range(pool_size)]
    draw = seeded_uniform_draw(
        lane=Lane.OUTCOME_BLIND_RANDOM, eligible=pool, quota=quota, seed=17
    )
    assert draw.inclusion_probability == pytest.approx(
        float(_oracle_probability(pool_size, quota))
    )


def test_a_short_pool_records_a_shortfall_and_never_borrows():
    """Quotas are caps. Protocol section 4.3: a shortfall is never reallocated."""
    pool = [f"cand_{index:02d}" for index in range(3)]
    draw = seeded_uniform_draw(
        lane=Lane.OUTCOME_BLIND_RANDOM, eligible=pool, quota=8, seed=0
    )
    assert draw.members == tuple(pool)
    assert draw.shortfall == 5
    # The probability is the REALISED one, not the requested quota over the
    # pool -- which would exceed 1 and be meaningless.
    assert draw.inclusion_probability == pytest.approx(1.0)


def test_the_draw_is_a_pure_function_of_its_seed():
    pool = [f"cand_{index:02d}" for index in range(12)]
    first = seeded_uniform_draw(
        lane=Lane.OUTCOME_BLIND_RANDOM, eligible=pool, quota=4, seed=99
    )
    again = seeded_uniform_draw(
        lane=Lane.OUTCOME_BLIND_RANDOM, eligible=pool, quota=4, seed=99
    )
    different = seeded_uniform_draw(
        lane=Lane.OUTCOME_BLIND_RANDOM, eligible=pool, quota=4, seed=100
    )
    assert first.members == again.members
    assert first.members != different.members


def test_deterministic_lanes_record_null_never_one():
    """The load-bearing rule of protocol section 4.11."""
    ranked = [f"cand_{index:02d}" for index in range(10)]
    top = deterministic_rank_draw(lane=Lane.TOP, ranked=ranked, quota=3)
    bottom = deterministic_rank_draw(lane=Lane.BOTTOM, ranked=ranked, quota=3)

    assert top.members == ("cand_00", "cand_01", "cand_02")
    assert bottom.members == ("cand_07", "cand_08", "cand_09")
    for draw in (top, bottom):
        assert draw.inclusion_probability is None
        assert draw.probability_origin is ProbabilityOrigin.DETERMINISTIC_RANK_SELECTION
        ok, _ = probability_is_wellformed(draw.lane, draw.inclusion_probability)
        assert ok


def test_a_deterministic_lane_claiming_certainty_is_rejected():
    ok, why = probability_is_wellformed(Lane.TOP, 1.0)
    assert not ok
    assert "must be null" in why


def test_a_sampled_lane_without_a_probability_is_rejected():
    ok, why = probability_is_wellformed(Lane.OUTCOME_BLIND_RANDOM, None)
    assert not ok
    assert "requires a probability" in why


def test_top_and_bottom_are_two_ends_of_one_ordering():
    """Protocol section 4.4: they are the same ranking, not two rankings."""
    ranked = [f"cand_{index:02d}" for index in range(10)]
    top = deterministic_rank_draw(lane=Lane.TOP, ranked=ranked, quota=4)
    bottom = deterministic_rank_draw(lane=Lane.BOTTOM, ranked=ranked, quota=4)
    assert not set(top.members) & set(bottom.members)
    assert list(top.members) + list(reversed(bottom.members)) == (
        ranked[:4] + list(reversed(ranked[-4:]))
    )


def test_a_staged_promotion_compounds_and_a_null_poisons_the_chain():
    assert cumulative_probability((0.5, 0.4)) == pytest.approx(0.2)
    assert cumulative_probability((0.5, None)) is None
    assert cumulative_probability(()) == pytest.approx(1.0)


def test_duplicate_candidate_ids_are_refused():
    with pytest.raises(ValueError, match="duplicate"):
        seeded_uniform_draw(
            lane=Lane.OUTCOME_BLIND_RANDOM, eligible=["a", "a"], quota=1, seed=0
        )
