"""The promotion policy: quotas, the cap, and what happens when things are thin.

Protocol phase B. The expectations are stated against the pre-registered table
directly, so a change to the constants breaks these tests rather than sliding
past them.
"""
from __future__ import annotations

import pytest

from scale1_line.lanes import Lane
from scale1_line.preregistration import (
    DIVERSITY_CAP,
    POOL_FLOOR,
    POOL_SIZE,
    RUNG_BY_HORIZON,
)
from scale1_line.promotion import (
    Attrition,
    plan_promotion,
    plan_rescue,
    quotas_for,
)
from scale1_line.row_contract import Horizon


def _pool(n: int) -> list[str]:
    return [f"cand_{index:03d}" for index in range(n)]


def _signatures(candidates, *, family_size: int = 1) -> dict[str, str]:
    return {
        candidate: f"family_{index // family_size}"
        for index, candidate in enumerate(candidates)
    }


def test_the_full_pool_uses_the_pre_registered_table():
    assert quotas_for(Horizon.N125, candidate_pool_size=POOL_SIZE) == {
        Lane.TOP: 24,
        Lane.OUTCOME_BLIND_RANDOM: 12,
        Lane.BOTTOM: 8,
    }
    assert quotas_for(Horizon.N400, candidate_pool_size=POOL_SIZE) == {
        Lane.TOP: 6,
        Lane.OUTCOME_BLIND_RANDOM: 4,
        Lane.BOTTOM: 4,
    }
    assert quotas_for(Horizon.N1000, candidate_pool_size=POOL_SIZE) == {
        Lane.TOP: 2,
        Lane.OUTCOME_BLIND_RANDOM: 2,
        Lane.BOTTOM: 2,
    }


def test_the_n1000_quota_is_fixed_and_never_scales_down():
    """Raised from the historical 1/1/1 on purpose: one unbiased deep
    observation per event cannot support an extreme-horizon transfer claim."""
    for pool in (100, 40, 8):
        assert quotas_for(Horizon.N1000, candidate_pool_size=pool) == {
            Lane.TOP: 2,
            Lane.OUTCOME_BLIND_RANDOM: 2,
            Lane.BOTTOM: 2,
        }


def test_a_short_pool_scales_by_this_lines_fractions_not_the_historical_shape():
    """Protocol section 4.3: a shortfall must not fall back to the older table."""
    quotas = quotas_for(Horizon.N125, candidate_pool_size=50)
    # 0.24 / 0.12 / 0.08 of 50, rounded up.
    assert quotas == {Lane.TOP: 12, Lane.OUTCOME_BLIND_RANDOM: 6, Lane.BOTTOM: 4}


def test_a_full_event_fills_every_stratum_without_overlap():
    ranked = _pool(60)
    plan = plan_promotion(
        horizon=Horizon.N125,
        ranked=ranked,
        eligible_for_blind_draw=ranked,
        signatures=_signatures(ranked),
        seed=5,
        candidate_pool_size=POOL_SIZE,
    )
    top = plan.ledger.members_of(Lane.TOP)
    blind = plan.ledger.members_of(Lane.OUTCOME_BLIND_RANDOM)
    bottom = plan.ledger.members_of(Lane.BOTTOM)

    assert len(top) == 24
    assert len(blind) == 12
    assert len(bottom) == 8
    assert not set(top) & set(blind)
    assert not set(top) & set(bottom)
    assert not set(blind) & set(bottom)
    assert plan.total_shortfall == 0
    assert not plan.degraded_pool


def test_top_and_bottom_are_the_two_ends_of_one_ordering():
    ranked = _pool(30)
    plan = plan_promotion(
        horizon=Horizon.N400,
        ranked=ranked,
        eligible_for_blind_draw=ranked,
        signatures=_signatures(ranked),
        seed=1,
        candidate_pool_size=POOL_SIZE,
    )
    assert plan.ledger.members_of(Lane.TOP) == tuple(ranked[:6])
    assert plan.ledger.members_of(Lane.BOTTOM) == tuple(ranked[-4:])


def test_a_thin_stratum_records_a_shortfall_and_never_borrows():
    """The load-bearing rule: an under-filled stratum does not take from
    another one, because that would silently change the lane ratio."""
    ranked = _pool(9)
    plan = plan_promotion(
        horizon=Horizon.N125,
        ranked=ranked,
        eligible_for_blind_draw=ranked,
        signatures=_signatures(ranked),
        seed=3,
        candidate_pool_size=POOL_SIZE,
    )
    top = plan.ledger.members_of(Lane.TOP)
    blind = plan.ledger.members_of(Lane.OUTCOME_BLIND_RANDOM)
    bottom = plan.ledger.members_of(Lane.BOTTOM)

    # 9 candidates cannot fill 24/12/8. Every lane is short; none is topped up.
    assert len(top) <= 24 and len(blind) <= 12 and len(bottom) <= 8
    assert len(top) + len(blind) + len(bottom) <= 9
    assert plan.total_shortfall > 0
    for draw in plan.ledger.draws:
        assert draw.quota == RUNG_BY_HORIZON[Horizon.N125].quota_for(draw.lane)


def test_a_pool_below_the_floor_is_flagged_not_skipped():
    ranked = _pool(POOL_FLOOR - 1)
    plan = plan_promotion(
        horizon=Horizon.N125,
        ranked=ranked,
        eligible_for_blind_draw=ranked,
        signatures=_signatures(ranked),
        seed=0,
        candidate_pool_size=POOL_FLOOR - 1,
    )
    assert plan.degraded_pool
    assert plan.promoted, "a degraded pool is flagged and still probed"


def test_the_diversity_cap_displaces_and_records_who_displaced_whom():
    """Protocol section 4.7: nothing is silently dropped."""
    ranked = _pool(40)
    # Every candidate in one family: the cap must bite hard.
    signatures = {candidate: "one_family" for candidate in ranked}
    plan = plan_promotion(
        horizon=Horizon.N125,
        ranked=ranked,
        eligible_for_blind_draw=ranked,
        signatures=signatures,
        seed=2,
        candidate_pool_size=POOL_SIZE,
    )
    top = plan.ledger.members_of(Lane.TOP)
    assert len(top) == DIVERSITY_CAP

    # WHICH six, not merely how many. The rule is that the cap removes the
    # LOWEST-ranked member of an over-represented family, so what survives is
    # the head of the ordering. Asserting only the count let an implementation
    # that kept the WORST six pass -- the exact failure section 4.7 exists to
    # prevent, and the exact shape of the screen bug that dropped 30 of 60.
    assert top == tuple(ranked[:DIVERSITY_CAP])

    assert plan.displaced, "capped-out candidates must be recorded"
    displaced_ids = {record.candidate_id for record in plan.displaced}
    # Nobody is both kept and displaced: the survivors are the head of the
    # ordering and everything the cap removed sits below them.
    assert displaced_ids.isdisjoint(top)
    assert set(ranked[DIVERSITY_CAP:]) >= displaced_ids
    for record in plan.displaced:
        assert record.reason == "diversity_cap_displaced"
        assert "one_family" in record.detail


def test_the_bottom_stratum_keeps_the_tail_when_the_cap_bites():
    """`bottom` is the other end of the SAME ordering, so the cap must take
    its members from the tail inward, not from the head."""
    ranked = _pool(40)
    signatures = {candidate: "one_family" for candidate in ranked}
    plan = plan_promotion(
        horizon=Horizon.N125,
        ranked=ranked,
        eligible_for_blind_draw=ranked,
        signatures=signatures,
        seed=2,
        candidate_pool_size=POOL_SIZE,
    )
    bottom = plan.ledger.members_of(Lane.BOTTOM)
    quota = min(len(bottom), DIVERSITY_CAP)
    assert bottom == tuple(ranked[-quota:])


def test_the_cap_keeps_the_highest_ranked_member_of_a_family():
    ranked = _pool(40)
    signatures = {candidate: "one_family" for candidate in ranked}
    plan = plan_promotion(
        horizon=Horizon.N400,
        ranked=ranked,
        eligible_for_blind_draw=ranked,
        signatures=signatures,
        seed=2,
        candidate_pool_size=POOL_SIZE,
    )
    top = plan.ledger.members_of(Lane.TOP)
    assert top == tuple(ranked[:6]), "the cap must not reorder within a stratum"


def test_the_blind_draw_carries_a_probability_and_the_rank_lanes_do_not():
    ranked = _pool(50)
    plan = plan_promotion(
        horizon=Horizon.N125,
        ranked=ranked,
        eligible_for_blind_draw=ranked,
        signatures=_signatures(ranked),
        seed=9,
        candidate_pool_size=POOL_SIZE,
    )
    for draw in plan.ledger.draws:
        if draw.lane is Lane.OUTCOME_BLIND_RANDOM:
            assert draw.inclusion_probability is not None
            assert 0.0 < draw.inclusion_probability <= 1.0
        else:
            assert draw.inclusion_probability is None


def test_attrition_is_carried_into_the_ledger():
    ranked = _pool(20)
    lost = [Attrition("cand_099", "quarantined", "loss spike")]
    plan = plan_promotion(
        horizon=Horizon.N125,
        ranked=ranked,
        eligible_for_blind_draw=ranked,
        signatures=_signatures(ranked),
        seed=4,
        candidate_pool_size=POOL_SIZE,
        attrition=lost,
    )
    block = plan.as_event_block()
    assert block["attrition"] == [
        {"candidate_id": "cand_099", "reason": "quarantined", "detail": "loss spike"}
    ]


def test_the_rescue_lane_is_additive_and_capped():
    quarantined = _pool(25)
    draw = plan_rescue(quarantined=quarantined, quota=10, seed=6)
    assert draw.lane is Lane.QUARANTINE_RESCUE
    assert len(draw.members) == 10
    assert draw.inclusion_probability == pytest.approx(10 / 25)


def test_the_plan_is_reproducible_from_its_seed():
    ranked = _pool(50)
    kwargs = dict(
        horizon=Horizon.N125,
        ranked=ranked,
        eligible_for_blind_draw=ranked,
        signatures=_signatures(ranked),
        candidate_pool_size=POOL_SIZE,
    )
    first = plan_promotion(seed=42, **kwargs)
    again = plan_promotion(seed=42, **kwargs)
    other = plan_promotion(seed=43, **kwargs)
    assert first.promoted == again.promoted
    assert first.ledger.members_of(
        Lane.OUTCOME_BLIND_RANDOM
    ) != other.ledger.members_of(Lane.OUTCOME_BLIND_RANDOM)


def test_the_screen_probes_everyone_and_the_diversity_cap_does_not_apply():
    """The cap protects the DEEP-label budget. At the screen there is no budget
    to consume, so applying it would silently drop most of a pool that shares a
    signature -- which is exactly what it did before this was separated out."""
    from scale1_line.promotion import plan_screen

    candidates = _pool(60)
    plan = plan_screen(candidates=candidates, candidate_pool_size=POOL_SIZE)
    assert plan.ledger.members_of(Lane.TOP) == tuple(candidates)
    assert plan.total_shortfall == 0
    assert not plan.displaced


def test_a_single_family_pool_is_screened_in_full():
    from scale1_line.promotion import plan_screen

    candidates = _pool(40)
    plan = plan_screen(candidates=candidates, candidate_pool_size=POOL_SIZE)
    assert len(plan.promoted) == 40


def test_the_screen_is_a_census_and_says_so_with_a_probability_of_one():
    """The screen measures everyone, so membership is certain BY CONSTRUCTION.

    Recording null here (the original mistake) poisoned every later stage:
    null propagates through the cumulative product, so the unbiased lane
    inherited a null cumulative at every rung and could weight nothing.
    """
    from scale1_line.promotion import plan_screen

    plan = plan_screen(candidates=_pool(10), candidate_pool_size=POOL_SIZE)
    draw = plan.ledger.draws[0]
    assert draw.inclusion_probability == 1.0
    assert draw.probability_origin.value == "census_all_candidates"


def test_a_census_factor_leaves_a_later_sampled_stage_untouched():
    """The whole point of the 1.0: it is the multiplicative identity."""
    from scale1_line.sampling import cumulative_probability

    assert cumulative_probability((1.0, 0.25)) == pytest.approx(0.25)


def test_only_the_census_may_record_a_probability_of_one():
    from scale1_line.lanes import Lane, ProbabilityOrigin, probability_is_wellformed

    ok, why = probability_is_wellformed(
        Lane.TOP, 1.0, ProbabilityOrigin.DETERMINISTIC_RANK_SELECTION
    )
    assert not ok and "purposive" in why

    ok, _ = probability_is_wellformed(
        Lane.TOP, 1.0, ProbabilityOrigin.CENSUS_ALL_CANDIDATES
    )
    assert ok

    # A census that is not certain is a contradiction in terms.
    ok, why = probability_is_wellformed(
        Lane.TOP, 0.5, ProbabilityOrigin.CENSUS_ALL_CANDIDATES
    )
    assert not ok and "every candidate" in why


def test_the_screen_refuses_a_duplicated_pool():
    from scale1_line.promotion import plan_screen

    with pytest.raises(ValueError, match="duplicate"):
        plan_screen(candidates=["a", "a"], candidate_pool_size=POOL_SIZE)
