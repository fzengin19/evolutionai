"""Effective sample size, lane discipline, and the frozen extreme-horizon cohort.

Protocol phase B requires the ESS estimator to reproduce a hand-computed value
on a synthetic clustered fixture. Both hand computations are written out.
"""
from __future__ import annotations

import pytest

from scale1_line.cohort import (
    COHORT_STRATA,
    draw_designated_event,
    select,
)
from scale1_line.lanes import Lane
from scale1_line.row_contract import Horizon
from scale1_line.statistics import (
    effective_sample_size,
    intra_cluster_correlation,
    may_carry_population_claim,
    report,
    unbiased_rows,
)


def _row(*, lane: str, event: int, tour: int, drop: float) -> dict:
    return {
        "candidate_id": f"cand_{event}_{drop}",
        "selection_context": {"lane": lane},
        "base_context": {"event_index": event, "tour_index": tour},
        "features": {"loss_drop_vs_base_last_window": drop},
    }


def test_unclustered_rows_keep_their_full_weight():
    """One row per cluster: the correction vanishes and ESS is the row count."""
    clusters = [[1.0], [2.0], [3.0], [4.0]]
    ess = effective_sample_size(clusters, cluster_name="event")
    assert ess.rows == 4
    assert ess.ess == pytest.approx(4.0)


def test_perfectly_correlated_clusters_collapse_to_the_cluster_count():
    """Every row in a cluster identical, clusters far apart: ICC is 1, so
    m_bar rows per cluster count as one. Hand computation:
        n = 12, m_bar = 4, ICC = 1  ->  ESS = 12 / (1 + 3 * 1) = 3."""
    clusters = [[1.0] * 4, [10.0] * 4, [100.0] * 4]
    ess = effective_sample_size(clusters, cluster_name="event")
    assert ess.intra_cluster_correlation == pytest.approx(1.0)
    assert ess.mean_cluster_size == pytest.approx(4.0)
    assert ess.ess == pytest.approx(3.0)
    assert ess.ess == pytest.approx(ess.rows / (1 + (4 - 1) * 1.0))


def test_uncorrelated_clusters_keep_almost_every_row():
    """Clusters drawn from one distribution: ICC near zero, ESS near n."""
    clusters = [
        [1.0, 2.0, 3.0, 4.0],
        [4.0, 3.0, 2.0, 1.0],
        [2.0, 3.0, 4.0, 1.0],
    ]
    ess = effective_sample_size(clusters, cluster_name="event")
    assert ess.intra_cluster_correlation == pytest.approx(0.0, abs=1e-9)
    assert ess.ess == pytest.approx(12.0)


def test_the_icc_is_never_negative():
    """A negative between-cluster component is an estimator artifact, not
    evidence of anti-correlation; letting it through would inflate ESS above
    the row count."""
    clusters = [[1.0, 5.0], [1.0, 5.0], [1.0, 5.0], [1.0, 5.0]]
    icc = intra_cluster_correlation(clusters)
    assert icc >= 0.0
    ess = effective_sample_size(clusters, cluster_name="event")
    assert ess.ess <= ess.rows


def test_an_empty_input_reports_zero_rather_than_dividing():
    ess = effective_sample_size([], cluster_name="event")
    assert ess.rows == 0 and ess.ess == 0.0


def test_only_the_unbiased_lane_may_carry_a_population_claim():
    assert may_carry_population_claim(Lane.OUTCOME_BLIND_RANDOM)
    for lane in (
        Lane.TOP,
        Lane.BOTTOM,
        Lane.QUARANTINE_RESCUE,
        Lane.REFERENCE,
        Lane.NULL_CANARY,
        Lane.EXTREME_HORIZON,
    ):
        assert not may_carry_population_claim(lane)


def test_the_census_reads_the_unbiased_lane_only():
    rows = [
        _row(lane="outcome_blind_random", event=0, tour=0, drop=0.1),
        _row(lane="outcome_blind_random", event=0, tour=0, drop=0.2),
        _row(lane="top", event=0, tour=0, drop=9.0),
        _row(lane="bottom", event=0, tour=0, drop=-9.0),
        _row(lane="outcome_blind_random", event=1, tour=0, drop=0.3),
    ]
    assert len(unbiased_rows(rows)) == 3
    census = report(rows, value_path="features.loss_drop_vs_base_last_window")
    assert census["lane"] == "outcome_blind_random"
    assert census["conditional_on"] == "health_passed_at_previous_horizon"
    assert census["rows"] == 3
    assert census["by_event"]["cluster"] == "event"
    assert census["by_tour"]["cluster"] == "tour"
    assert census["by_event"]["rows"] == 3


def test_the_census_reports_both_cluster_levels():
    rows = [
        _row(lane="outcome_blind_random", event=event, tour=tour, drop=0.1 * event)
        for tour in (0, 1)
        for event in (0, 1, 2)
    ]
    census = report(rows, value_path="features.loss_drop_vs_base_last_window")
    assert census["by_event"]["clusters"] == 3
    assert census["by_tour"]["clusters"] == 2


# --------------------------------------------------------------------------
# The extreme-horizon cohort
# --------------------------------------------------------------------------


def _survivor(candidate_id: str, drop: float, status: str = "completed") -> dict:
    return {
        "candidate_id": candidate_id,
        "probe": {"probe_status": status, "steps_requested": 1000},
        "features": {"loss_drop_vs_base_last_window": drop},
    }


def test_the_cohort_is_stratified_and_every_member_carries_a_probability():
    survivors = [
        _survivor("a", 0.9),
        _survivor("b", 0.5),
        _survivor("c", 0.1),
        _survivor("d", -0.4),
        _survivor("e", -0.9),
    ]
    cohort = select(event_index=7, survivors=survivors, seed=3)
    assert len(cohort.members) == len(COHORT_STRATA)
    assert {member.stratum for member in cohort.members} == set(COHORT_STRATA)
    assert len({member.candidate_id for member in cohort.members}) == len(
        cohort.members
    )
    for member in cohort.members:
        assert 0.0 < member.inclusion_probability <= 1.0


def test_the_cohort_is_a_fresh_probe_and_says_so_in_the_record():
    """Protocol section 4.6: the resume path is deliberately not taken."""
    cohort = select(
        event_index=1, survivors=[_survivor("a", 0.5), _survivor("b", 0.1)], seed=1
    )
    block = cohort.as_event_block()
    assert cohort.resumed is False
    assert block["measurement"] == "fresh_probe_from_base"
    assert block["horizon"] == int(Horizon.N3000)


def test_the_cohort_never_participates_in_selection():
    """It deliberately contains bottom-stratum members, so treating it as a
    ranking rung would let a candidate chosen FOR being bad win the event."""
    cohort = select(
        event_index=1,
        survivors=[_survivor("good", 0.9), _survivor("bad", -0.9)],
        seed=1,
    )
    assert cohort.as_event_block()["participates_in_selection"] is False


def test_an_incomplete_probe_cannot_contribute_a_member():
    survivors = [
        _survivor("a", 0.9, status="failed"),
        _survivor("b", 0.5),
        _survivor("c", 0.1),
    ]
    cohort = select(event_index=0, survivors=survivors, seed=0)
    assert "a" not in {member.candidate_id for member in cohort.members}


def test_an_unmeasurable_drop_cannot_contribute_a_member():
    survivors = [
        {
            "candidate_id": "a",
            "probe": {"probe_status": "completed", "steps_requested": 1000},
            "features": {"loss_drop_vs_base_last_window": None},
        },
        _survivor("b", 0.5),
        _survivor("c", 0.1),
    ]
    cohort = select(event_index=0, survivors=survivors, seed=0)
    assert "a" not in {member.candidate_id for member in cohort.members}


def test_an_empty_survivor_set_yields_an_empty_cohort_rather_than_raising():
    assert select(event_index=0, survivors=[], seed=0).members == ()


def test_the_designated_event_is_drawn_at_tour_start_and_is_reproducible():
    first = draw_designated_event(tour_index=0, seed=5, event_count=15)
    again = draw_designated_event(tour_index=0, seed=5, event_count=15)
    other_tour = draw_designated_event(tour_index=1, seed=5, event_count=15)
    assert first == again
    assert 0 <= first < 15
    assert other_tour != first, (
        "different tours must land the stage at different depths -- that is "
        "the only way it ever covers more than one chain depth"
    )


# --------------------------------------------------------------------------
# The cohort's strata are BANDS, not single candidates
# --------------------------------------------------------------------------


def test_the_named_bands_are_disjoint_thirds_and_the_anchor_is_everyone():
    from scale1_line.cohort import _stratum_pools

    ids = [f"c{i}" for i in range(6)]
    pools = _stratum_pools(ids)

    assert pools["top_finite"] == ["c0", "c1"]
    assert pools["middle_finite"] == ["c2", "c3"]
    assert pools["bottom_finite"] == ["c4", "c5"]
    # The anchor is uniform over the WHOLE set, which is what makes it an
    # anchor; a band would inherit the band's bias.
    assert pools["random_finite"] == ids

    named = ("top_finite", "middle_finite", "bottom_finite")
    seen: set[str] = set()
    for stratum in named:
        band = set(pools[stratum])
        assert not (band & seen), f"{stratum} overlaps an earlier band"
        seen |= band


def test_no_band_is_a_single_candidate_at_the_preregistered_pool_size():
    """A one-candidate band is not a stratum, it is a fixed choice.

    This is the defect the bands replaced: four strata over singleton pools,
    two of which were the same singleton.
    """
    from scale1_line.cohort import _stratum_pools
    from scale1_line.preregistration import RUNG_BY_HORIZON
    from scale1_line.row_contract import Horizon

    probed = RUNG_BY_HORIZON[Horizon.N1000].probed
    pools = _stratum_pools([f"c{i}" for i in range(probed)])
    for stratum, pool in pools.items():
        assert len(pool) > 1, f"{stratum} degenerated to {pool}"


def test_the_anchor_is_drawn_before_the_bands_remove_anything():
    from scale1_line.cohort import COHORT_STRATA

    assert COHORT_STRATA[0] == "random_finite"


def test_an_exhausted_band_is_recorded_unfilled_rather_than_refilled():
    """Filling a `bottom_finite` slot from everyone and still calling it
    `bottom_finite` would put a lie in the column the whole stage rests on."""
    from scale1_line.cohort import select as select_cohort

    survivors = [
        {
            "candidate_id": "only",
            "probe": {"probe_status": "completed"},
            "features": {"loss_drop_vs_base_last_window": 0.2},
        }
    ]
    cohort = select_cohort(event_index=0, survivors=survivors, seed=1)

    assert len(cohort.members) == 1
    assert cohort.members[0].candidate_id == "only"
    assert set(cohort.unfilled_strata) == {
        "top_finite",
        "middle_finite",
        "bottom_finite",
    }
    block = cohort.as_event_block()
    assert block["unfilled_strata"] == list(cohort.unfilled_strata)


def test_the_bands_stay_disjoint_at_every_pool_size():
    """Disjointness is what the protocol pins, so it must hold everywhere.

    The first version fell back to the whole ordering when the middle band
    came up empty, which kept the `middle_finite` label over a completely
    different population -- the same lie as refilling an exhausted band.
    """
    from scale1_line.cohort import _stratum_pools

    for n in range(1, 13):
        ids = [f"c{i}" for i in range(n)]
        pools = _stratum_pools(ids)
        seen: set[str] = set()
        for stratum in ("top_finite", "middle_finite", "bottom_finite"):
            band = set(pools[stratum])
            assert not (band & seen), f"n={n}: {stratum} overlaps an earlier band"
            seen |= band
        assert pools["random_finite"] == ids


def test_the_recorded_probability_is_the_unconditional_one():
    """The draw excludes what earlier strata took; the RECORDED probability
    must not.

    Marginalising over the anchor's pick gives exactly 1/|band| whether or not
    the anchor landed inside the band, so recording 1/(|band|-1) -- the
    conditional value the first version wrote -- overstated the weight of
    roughly a third of the cohort.
    """
    from scale1_line.cohort import _stratum_pools, select as select_cohort

    survivors = [
        {
            "candidate_id": f"c{i}",
            "probe": {"probe_status": "completed"},
            "features": {"loss_drop_vs_base_last_window": 1.0 - i / 100},
        }
        for i in range(6)
    ]
    ordering = [f"c{i}" for i in range(6)]
    bands = _stratum_pools(ordering)

    # Every seed, so the assertion covers the case where the anchor lands
    # inside a band and the case where it does not.
    for seed in range(12):
        cohort = select_cohort(event_index=0, survivors=survivors, seed=seed)
        for member in cohort.members:
            expected = 1.0 / len(bands[member.stratum])
            assert member.inclusion_probability == pytest.approx(expected)
            assert member.stratum_size == len(bands[member.stratum])


def test_the_cohort_members_are_distinct_candidates():
    """Four strata, four probes: the draw must not hand the same candidate
    two slots, which would collide on the ledger key."""
    from scale1_line.cohort import select as select_cohort

    survivors = [
        {
            "candidate_id": f"c{i}",
            "probe": {"probe_status": "completed"},
            "features": {"loss_drop_vs_base_last_window": 1.0 - i / 100},
        }
        for i in range(6)
    ]
    for seed in range(12):
        cohort = select_cohort(event_index=0, survivors=survivors, seed=seed)
        ids = [member.candidate_id for member in cohort.members]
        assert len(ids) == len(set(ids))


def test_a_one_candidate_band_is_flagged_degenerate():
    from scale1_line.cohort import select as select_cohort

    survivors = [
        {
            "candidate_id": f"c{i}",
            "probe": {"probe_status": "completed"},
            "features": {"loss_drop_vs_base_last_window": 1.0 - i / 10},
        }
        for i in range(4)
    ]
    cohort = select_cohort(event_index=0, survivors=survivors, seed=7)
    by_stratum = {member.stratum: member for member in cohort.members}
    # n=4 gives band=1, so the two extreme bands hold one candidate each.
    assert by_stratum["top_finite"].degenerate is True
    assert by_stratum["random_finite"].degenerate is False
