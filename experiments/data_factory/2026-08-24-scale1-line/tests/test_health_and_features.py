"""Health verdicts, the rescue criterion, and the derived feature math.

Protocol phase B. The severity split is the part worth testing hardest: a hard
flag ELIMINATES, quarantine only excludes from ranking, and collapsing the two
would destroy the only source of shock-then-recover labels in the dataset.
"""
from __future__ import annotations

import math

import pytest

from scale1_line.health import (
    ISLAND_ALIVE_FLOOR,
    RECOVERY_CRITERION_ID,
    assess,
    assess_recovery,
)
from scale1_line.features import (
    alive_ratio,
    coefficient_of_variation,
    dead_layer_count,
    derive,
    late_slope,
    max_loss_spike,
    rank_by_raw_drop,
    raw_loss_drop,
    steps_to_recover,
    trailing_window,
)

CLEAN = dict(
    constructed=True,
    identity_preserved=True,
    loss_series=[3.0, 2.8, 2.6, 2.5, 2.4, 2.3],
    dock_time_loss=3.0,
    island_alive_ratio=1.0,
    max_loss_spike=0.0,
    spike_bound=0.5,
)


def test_a_clean_candidate_is_neither_broken_nor_quarantined():
    verdict = assess(**CLEAN)
    assert not verdict.hard_broken
    assert not verdict.quarantined
    assert verdict.eligible_for_ranking


def test_a_construct_failure_is_hard_and_stops_there():
    verdict = assess(**{**CLEAN, "constructed": False})
    assert verdict.hard_broken
    assert not verdict.quarantined
    assert verdict.as_row_blocks()["broken"]["construct_fail"] is True


def test_an_identity_failure_is_hard():
    verdict = assess(**{**CLEAN, "identity_preserved": False})
    assert verdict.hard_broken
    assert verdict.as_row_blocks()["broken"]["identity_fail"] is True


def test_a_non_finite_loss_is_hard():
    verdict = assess(**{**CLEAN, "loss_series": [3.0, float("nan"), 2.0]})
    assert verdict.hard_broken
    assert verdict.as_row_blocks()["broken"]["diverge"] is True


def test_sustained_divergence_is_hard_but_a_single_bad_step_is_not():
    """Divergence is judged on the trailing window -- the same window the raw
    drop is measured over -- so a candidate is never called diverged on a
    stretch the ranking never looked at."""
    diverged = assess(**{**CLEAN, "loss_series": [3.0, 3.5, 4.0, 4.5, 5.0, 5.5]})
    assert diverged.hard_broken

    blipped = assess(**{**CLEAN, "loss_series": [3.0, 9.0, 2.6, 2.5, 2.4, 2.3]})
    assert not blipped.hard_broken


def test_a_dead_gradient_is_hard():
    verdict = assess(**{**CLEAN, "island_alive_ratio": ISLAND_ALIVE_FLOOR - 0.01})
    assert verdict.hard_broken
    assert verdict.as_row_blocks()["broken"]["dead_gradient"] is True


def test_a_loss_spike_quarantines_rather_than_eliminates():
    verdict = assess(**{**CLEAN, "max_loss_spike": 1.0, "spike_bound": 0.5})
    assert not verdict.hard_broken
    assert verdict.quarantined
    assert not verdict.eligible_for_ranking
    assert verdict.as_row_blocks()["broken"]["loss_spike"] is True


def test_a_gate_shock_quarantines():
    verdict = assess(**{**CLEAN, "gate_delta_shock": True})
    assert verdict.quarantined
    assert verdict.as_row_blocks()["broken"]["gate_delta_shock"] is True


def test_hard_and_quarantined_are_never_both_set():
    for override in (
        {"constructed": False},
        {"identity_preserved": False},
        {"island_alive_ratio": 0.0},
        {"max_loss_spike": 5.0, "spike_bound": 0.1},
        {"gate_delta_shock": True},
    ):
        verdict = assess(**{**CLEAN, **override})
        assert not (verdict.hard_broken and verdict.quarantined)
        blocks = verdict.as_row_blocks()
        assert blocks["objective_broken"] == (
            blocks["hard_broken"] or blocks["quarantined"]
        )


def test_recovery_needs_all_four_conditions_never_loss_alone():
    shocked = assess(**{**CLEAN, "max_loss_spike": 1.0, "spike_bound": 0.5})
    recovered = assess_recovery(
        verdict=shocked,
        final_loss=2.9,
        dock_time_loss=3.0,
        max_loss_spike=1.0,
        spike_bound=0.5,
        island_alive_ratio=1.0,
    )
    assert recovered.recovered
    assert recovered.criterion_id == RECOVERY_CRITERION_ID
    assert all(recovered.conditions.values())

    # The loss came back, but the island is dead: NOT recovered.
    loss_only = assess_recovery(
        verdict=shocked,
        final_loss=2.9,
        dock_time_loss=3.0,
        max_loss_spike=1.0,
        spike_bound=0.5,
        island_alive_ratio=0.1,
    )
    assert not loss_only.recovered
    assert loss_only.conditions["loss_returned"]
    assert not loss_only.conditions["island_alive"]


def test_recovery_requires_the_excess_to_have_closed():
    shocked = assess(**{**CLEAN, "max_loss_spike": 10.0, "spike_bound": 0.5})
    verdict = assess_recovery(
        verdict=shocked,
        final_loss=2.9,
        dock_time_loss=3.0,
        max_loss_spike=10.0,
        spike_bound=0.5,
        island_alive_ratio=1.0,
    )
    assert not verdict.recovered
    assert not verdict.conditions["excess_closed"]


# --------------------------------------------------------------------------
# Feature math
# --------------------------------------------------------------------------


def test_the_trailing_window_is_the_last_third_and_never_empty():
    assert trailing_window(9) == 3
    assert trailing_window(2) == 1
    assert trailing_window(0) == 1


def test_a_positive_raw_drop_means_the_candidate_improved():
    base = [3.0] * 9
    grown = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.5, 2.5, 2.5]
    assert raw_loss_drop(base, grown) == pytest.approx(0.5)


def test_a_level_shift_common_to_both_arms_cancels_exactly():
    """The drop is measured on IDENTICAL batches, so a shift shared by base and
    candidate cancels. Protocol section 8.7 rests on this."""
    base = [3.0, 3.1, 2.9, 3.0, 3.2, 3.0]
    grown = [2.5, 2.6, 2.4, 2.5, 2.7, 2.5]
    shift = 1.7
    assert raw_loss_drop(base, grown) == pytest.approx(
        raw_loss_drop([b + shift for b in base], [g + shift for g in grown])
    )


def test_an_unmeasurable_drop_is_none_and_never_zero():
    assert raw_loss_drop([], []) is None
    assert raw_loss_drop([float("nan")] * 3, [float("nan")] * 3) is None


def test_misaligned_series_are_refused():
    with pytest.raises(ValueError, match="step-aligned"):
        raw_loss_drop([1.0, 2.0], [1.0])


def test_unmeasurable_candidates_rank_last_and_ties_keep_generation_order():
    scored = [("a", 0.5), ("b", None), ("c", 0.5), ("d", 0.9)]
    assert rank_by_raw_drop(scored) == ("d", "a", "c", "b")


def test_late_slope_is_signed_and_needs_two_points():
    assert late_slope([5.0, 4.0, 3.0, 2.0, 1.0, 0.0]) < 0
    assert late_slope([1.0]) is None


def test_spike_and_recovery_read_against_the_dock_time_loss():
    series = [3.0, 4.2, 3.6, 2.9, 2.8]
    assert max_loss_spike(series, dock_time_loss=3.0) == pytest.approx(1.2)
    assert steps_to_recover(series, dock_time_loss=3.0) == 0
    assert steps_to_recover([4.0, 3.9, 3.8], dock_time_loss=3.0) is None


def test_alive_ratio_counts_finite_non_zero_steps():
    assert alive_ratio([1.0, 0.0, 2.0, float("nan")]) == pytest.approx(0.5)
    assert alive_ratio([]) is None


def test_dead_layer_count_finds_the_gene_receiving_nothing():
    layers = [[1.0, 0.0, 2.0], [1.5, 0.0, 2.5], [1.2, 0.0, 2.2]]
    assert dead_layer_count(layers) == 1
    assert dead_layer_count([]) is None
    with pytest.raises(ValueError, match="ragged"):
        dead_layer_count([[1.0, 2.0], [1.0]])


def test_coefficient_of_variation_is_none_when_it_cannot_be_formed():
    assert coefficient_of_variation([1.0, 1.0, 1.0]) == pytest.approx(0.0)
    assert coefficient_of_variation([1.0]) is None
    assert coefficient_of_variation([1.0, -1.0]) is None


def test_derive_produces_the_whole_scalar_family():
    features = derive(
        base_loss_series=[3.0] * 6,
        grown_loss_series=[3.0, 2.9, 2.8, 2.7, 2.6, 2.5],
        dock_time_loss=3.0,
        island_grad_rms_series=[0.1, 0.2, 0.15, 0.12, 0.11, 0.1],
        island_layer_grad_rms_series=[[0.1, 0.0]] * 6,
        gate_value_series=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        optimizer_relative_distance_series=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    )
    # Window is the last third: 2 of 6 steps -> deltas 0.4 and 0.5, median 0.45.
    assert features["loss_drop_vs_base_last_window"] == pytest.approx(0.45)
    assert features["dead_layer_count"] == 1
    assert features["gate_value_final"] == pytest.approx(0.5)
    assert features["island_grad_alive_ratio"] == pytest.approx(1.0)
    assert all(
        value is None or isinstance(value, (int, float))
        for value in features.values()
    )


def test_derive_is_reproducible_from_the_stored_series_alone():
    """Phase C requires features to re-derive offline byte-identically. The
    property that makes that possible is that `derive` is a pure function."""
    kwargs = dict(
        base_loss_series=[3.0, 2.9, 2.8, 2.7],
        grown_loss_series=[3.0, 2.8, 2.6, 2.4],
        dock_time_loss=3.0,
    )
    assert derive(**kwargs) == derive(**kwargs)


# --------------------------------------------------------------------------
# A diverged run writes NaN; NaN is not a measurement
# --------------------------------------------------------------------------


def test_a_nan_validation_loss_is_absent_rather_than_propagated():
    """NaN here is a certainty, not an edge case: it is what divergence
    writes. Passing it through poisons every statistic it reaches."""
    import math

    from scale1_line.late_labels import realized_validation_gain

    rows = [
        {"segment_index": 0, "round_index": 0, "val_loss": 0.4},
        {"segment_index": 0, "round_index": 1, "val_loss": float("nan")},
        {"segment_index": 1, "round_index": 0, "val_loss": 0.5},
    ]
    gain = realized_validation_gain(round_rows=rows, committing_segment_index=0)
    assert gain is None or math.isfinite(gain)


def test_an_infinite_validation_loss_is_treated_the_same_way():
    import math

    from scale1_line.late_labels import realized_validation_gain

    rows = [
        {"segment_index": 0, "round_index": 0, "val_loss": float("inf")},
        {"segment_index": 1, "round_index": 0, "val_loss": 0.5},
    ]
    gain = realized_validation_gain(round_rows=rows, committing_segment_index=0)
    assert gain is None or math.isfinite(gain)


def test_a_finite_boundary_pair_still_computes_the_gain():
    """The guard must not swallow the ordinary case it sits in front of."""
    from scale1_line.late_labels import realized_validation_gain

    rows = [
        {"segment_index": 0, "round_index": 0, "val_loss": 0.9},
        {"segment_index": 0, "round_index": 1, "val_loss": 0.7},
        {"segment_index": 1, "round_index": 0, "val_loss": 0.5},
    ]
    gain = realized_validation_gain(round_rows=rows, committing_segment_index=0)
    assert gain == pytest.approx(0.2)


# --------------------------------------------------------------------------
# The health gate's thresholds are PRE-REGISTERED, not inline
# --------------------------------------------------------------------------


def test_every_health_threshold_lives_in_the_preregistration():
    """A threshold the code owns can be tuned after seeing the data it
    produced, which is the one thing pre-registration exists to prevent.

    All four gate the dataset, and until 2026-08-25 none of them were written
    down: they sat inline in `health.py` while `preregistration.py`'s own
    docstring promised that no other module carries a protocol constant.
    """
    import ast
    from pathlib import Path

    from scale1_line import health, preregistration

    NAMES = (
        "DIVERGENCE_MARGIN",
        "ISLAND_ALIVE_FLOOR",
        "EXCESS_MULTIPLE",
        "SPIKE_BOUND",
        "RECOVERY_CRITERION_ID",
    )
    for name in NAMES:
        assert hasattr(preregistration, name), f"{name} is not pre-registered"
        assert getattr(health, name) is getattr(preregistration, name)

    # And `health.py` must not re-declare any of them: an assignment there
    # would shadow the pre-registered value while still passing the identity
    # check above at import time only by coincidence.
    source = Path(health.__file__).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in NAMES:
                    raise AssertionError(
                        f"health.py re-declares {target.id} at line {node.lineno}"
                    )


def test_the_spike_bound_clears_the_measured_noise_floor():
    """Pinned to the calibration in `results/spike_bound_calibration.md`.

    The base wanders up to ~0.20 nats with NO growth at all (three seeds:
    0.1971, 0.1993, 0.1914 -- measured on the real device at this geometry).
    A bound at or below that quarantines healthy candidates for ordinary
    batch-to-batch variation, so the floor is a hard lower bound on any
    future revision of this constant, not a suggestion.
    """
    from scale1_line.preregistration import SPIKE_BOUND

    MEASURED_NOISE_CEILING = 0.1993  # the worst of the three seeds
    assert SPIKE_BOUND > MEASURED_NOISE_CEILING
    # And with margin: a docked candidate adds the ramping gate's variance on
    # top of the floor, and that part was not measured.
    assert SPIKE_BOUND >= 2.0 * MEASURED_NOISE_CEILING


def test_a_spike_inside_the_noise_floor_is_not_a_quarantine():
    from scale1_line.health import assess
    from scale1_line.preregistration import SPIKE_BOUND

    verdict = assess(
        constructed=True,
        identity_preserved=True,
        loss_series=[3.0, 3.15, 3.0, 2.9],
        dock_time_loss=3.0,
        max_loss_spike=0.19,
        island_alive_ratio=1.0,
        gate_delta_shock=False,
        spike_bound=SPIKE_BOUND,
    )
    assert not verdict.hard_broken
    assert not verdict.quarantined


def test_a_spike_well_past_the_bound_is_a_quarantine_not_an_elimination():
    """Shocked is not broken: the candidate stays in the data and stays
    eligible for rescue."""
    from scale1_line.health import assess
    from scale1_line.preregistration import SPIKE_BOUND

    verdict = assess(
        constructed=True,
        identity_preserved=True,
        loss_series=[3.0, 4.2, 3.1, 2.95],
        dock_time_loss=3.0,
        max_loss_spike=SPIKE_BOUND * 2.4,
        island_alive_ratio=1.0,
        gate_delta_shock=False,
        spike_bound=SPIKE_BOUND,
    )
    assert verdict.quarantined
    assert not verdict.hard_broken
    assert verdict.flags["loss_spike"] is True
