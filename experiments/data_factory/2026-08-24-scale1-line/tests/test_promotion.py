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
    assert len(plan.ledger.members_of(Lane.TOP)) == DIVERSITY_CAP
    assert plan.displaced, "capped-out candidates must be recorded"
    for record in plan.displaced:
        assert record.reason == "diversity_cap_displaced"
        assert "one_family" in record.detail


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
