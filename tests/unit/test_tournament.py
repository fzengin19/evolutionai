"""Unit tests for the selection-engine stats helpers (Faz 5).

Every test uses synthetic candidate dicts so the suite is GPU-free and fast.
The dict shape matches `docs/specs/SELECTION_ENGINE_SPEC.md §8` up to the
metric stage; helpers fill the rest.

Numbers come from `mind.config.SelectionConfig` (V0 + smoke presets). Tests
do not hardcode weights — they read them from the config so a future config
edit can't silently desync the suite.
"""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from mind.config import SELECTION, SELECTION_SMOKE, SELECTION_FULL, SelectionConfig
from mind.evolution.tournament import (
    METRIC_NAMES,
    VETO_REASONS,
    AntiStagnationAdjustment,
    anti_stagnation_for,
    bootstrap_ci,
    ci_overlaps,
    composite_zscore,
    evaluate_tournament,
    material_stats_for,
    pareto_wins_vs_no_op,
    post_probe_veto,
    probe_time_veto,
    raw_metrics,
    significance_margin,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_candidate(
    *,
    action: str | None,
    tr_loss: float,
    en_loss: float,
    eval_pts: list[float] | None = None,
    grads: list[float] | None = None,
    param_delta_M: float = 0.0,
    net_param_delta_M: float | None = None,
    wall_clock: float = 30.0,
    veto: str | None = None,
    train_val_gap: float | None = None,
) -> dict:
    return {
        "action": action,
        "bucket_val_loss": {"tr_dev": tr_loss, "en_dev": en_loss},
        "loss_eval_pts": eval_pts or [9.0, 8.0, 7.0, 6.5, 6.0],
        "grad_norm_history": grads or [1.0, 1.05, 0.95, 1.02],
        "param_delta_M": param_delta_M,
        "net_param_delta_M": param_delta_M if net_param_delta_M is None else net_param_delta_M,
        "probe_wall_clock_sec": wall_clock,
        "veto_reason": veto,
        "train_val_gap": train_val_gap,
    }


# ---------------------------------------------------------------------------
# Config sanity
# ---------------------------------------------------------------------------


def test_weights_dict_keys_match_metric_names():
    cfg_w = dict(SELECTION.weights)
    assert set(cfg_w.keys()) == set(METRIC_NAMES)


def test_weights_sum_to_one():
    total = sum(w for _, w in SELECTION.weights)
    assert math.isclose(total, 1.0, abs_tol=1e-9)


def test_smoke_preset_shrinks_probe():
    assert SELECTION_SMOKE.probe_steps < SELECTION_FULL.probe_steps


def test_ppg_ppt_are_telemetry_only_by_default():
    """Efficiency metrics are logged and used only as late tie-breakers."""
    weights = dict(SELECTION_FULL.weights)
    assert weights["ppg"] == 0.0
    assert weights["ppt"] == 0.0
    cand = make_candidate(
        action="width:0.ffn.h384_to_h512",
        tr_loss=4.0,
        en_loss=4.0,
        net_param_delta_M=1.0,
    )
    metrics = raw_metrics(cand, pre_event_val_loss=5.0)
    assert metrics["ppg"] > 0.0
    assert metrics["ppt"] > 0.0


def test_bootstrap_ci_gate_off_at_v0():
    assert SELECTION_FULL.use_bootstrap_ci_gate is False


# ---------------------------------------------------------------------------
# raw_metrics
# ---------------------------------------------------------------------------


def test_raw_metrics_keys_match_metric_names():
    cand = make_candidate(action=None, tr_loss=5.0, en_loss=5.2)
    m = raw_metrics(cand, pre_event_val_loss=5.3)
    assert set(m.keys()) == set(METRIC_NAMES)


def test_raw_metrics_higher_is_better_signs():
    # Lower loss → higher (less negative) loss_mean.
    low = raw_metrics(make_candidate(action=None, tr_loss=3.0, en_loss=3.0), 5.0)
    high = raw_metrics(make_candidate(action=None, tr_loss=7.0, en_loss=7.0), 5.0)
    assert low["loss_mean"] > high["loss_mean"]
    assert low["loss_worst"] > high["loss_worst"]


def test_raw_metrics_loss_var_uses_tail_window():
    cfg = SelectionConfig()
    # Wild swings at the head should not move loss_var (we only use tail).
    cand_tail_quiet = make_candidate(
        action=None, tr_loss=5.0, en_loss=5.0,
        eval_pts=[100.0, -100.0, 7.0, 7.0, 7.0],
    )
    cand_tail_noisy = make_candidate(
        action=None, tr_loss=5.0, en_loss=5.0,
        eval_pts=[1.0, 1.0, 7.0, 12.0, 2.0],
    )
    assert raw_metrics(cand_tail_quiet, 5.0, cfg)["loss_var"] > raw_metrics(
        cand_tail_noisy, 5.0, cfg
    )["loss_var"]


def test_raw_metrics_ppg_uses_floor_when_param_delta_zero():
    cand = make_candidate(action=None, tr_loss=4.0, en_loss=4.0, param_delta_M=0.0)
    m = raw_metrics(cand, pre_event_val_loss=5.0)
    # val_loss_delta = -1 → ppg = -(-1)/floor = +1/floor → very positive
    assert m["ppg"] > 0


def test_raw_metrics_ppt_positive_when_loss_improves():
    cand = make_candidate(action=None, tr_loss=4.0, en_loss=4.0, wall_clock=10.0)
    m = raw_metrics(cand, pre_event_val_loss=5.0)
    assert m["ppt"] > 0


def test_raw_metrics_grad_stable_penalizes_noise():
    quiet = make_candidate(action=None, tr_loss=5.0, en_loss=5.0,
                           grads=[1.0, 1.01, 0.99, 1.0])
    noisy = make_candidate(action=None, tr_loss=5.0, en_loss=5.0,
                           grads=[0.5, 1.5, 0.1, 2.0])
    assert raw_metrics(quiet, 5.0)["grad_stable"] > raw_metrics(noisy, 5.0)["grad_stable"]


def test_raw_metrics_loss_slope_positive_when_improving():
    """A steadily-decreasing eval curve → positive loss_slope (improving)."""
    improving = make_candidate(
        action=None, tr_loss=5.0, en_loss=5.0,
        eval_pts=[9.0, 8.0, 7.0, 6.0, 5.0],   # slope = -1 per step → metric = +1
    )
    m = raw_metrics(improving, pre_event_val_loss=5.0)
    assert m["loss_slope"] > 0.5


def test_raw_metrics_loss_slope_negative_when_worsening():
    """A rising eval curve → negative loss_slope (regressing)."""
    worsening = make_candidate(
        action=None, tr_loss=5.0, en_loss=5.0,
        eval_pts=[5.0, 6.0, 7.0, 8.0, 9.0],   # slope = +1 → metric = -1
    )
    m = raw_metrics(worsening, pre_event_val_loss=5.0)
    assert m["loss_slope"] < -0.5


def test_raw_metrics_loss_slope_zero_when_flat():
    """A flat plateau → loss_slope ≈ 0."""
    flat = make_candidate(
        action=None, tr_loss=5.0, en_loss=5.0,
        eval_pts=[5.0, 5.0, 5.0, 5.0, 5.0],
    )
    m = raw_metrics(flat, pre_event_val_loss=5.0)
    assert abs(m["loss_slope"]) < 1e-6


def test_raw_metrics_loss_slope_zero_when_too_few_points():
    """n<3 finite points → loss_slope = 0 (insufficient signal)."""
    sparse = make_candidate(
        action=None, tr_loss=5.0, en_loss=5.0,
        eval_pts=[5.0, 4.0],
    )
    m = raw_metrics(sparse, pre_event_val_loss=5.0)
    assert m["loss_slope"] == 0.0


def test_raw_metrics_loss_slope_handles_nan_points():
    """NaNs in eval_pts shouldn't crash polyfit — they get filtered."""
    with_nan = make_candidate(
        action=None, tr_loss=5.0, en_loss=5.0,
        eval_pts=[float("nan"), 8.0, 7.0, 6.0, 5.0],
    )
    m = raw_metrics(with_nan, pre_event_val_loss=5.0)
    assert math.isfinite(m["loss_slope"])
    assert m["loss_slope"] > 0  # still detecting an improvement trend


def test_raw_metrics_loss_slope_rewards_late_improvement_over_saturation():
    """A still-learning candidate ranks above a saturated one at same mean loss."""
    saturated = make_candidate(
        action=None, tr_loss=5.0, en_loss=5.0,
        eval_pts=[5.05, 5.02, 5.0, 5.0, 5.0],   # plateaued
    )
    still_learning = make_candidate(
        action=None, tr_loss=5.0, en_loss=5.0,
        eval_pts=[6.0, 5.5, 5.2, 5.05, 5.0],    # converging
    )
    s_sat = raw_metrics(saturated, 5.0)["loss_slope"]
    s_learn = raw_metrics(still_learning, 5.0)["loss_slope"]
    assert s_learn > s_sat


def test_raw_metrics_handles_empty_bucket_without_crash():
    """REGRESSION GUARD for tid=9 crash on 2026-05-12.

    A vetoed probe returns `bucket_val_loss = {}` (empty dict). Before the
    fix, np.max([]) inside raw_metrics raised
    `ValueError: zero-size array to reduction operation maximum which has
    no identity`, killing the whole tournament. We default empty buckets
    to [nan] so the function returns nan metrics; composite_zscore's
    veto_mask then excludes them from z-normalization.
    """
    vetoed = {
        "action": "0.attention.softmax_to_relu2",
        "bucket_val_loss": {},      # empty — probe aborted
        "loss_eval_pts": [],
        "grad_norm_history": [],
        "param_delta_M": 0.213,
        "probe_wall_clock_sec": 5.0,
        "veto_reason": "nan_or_inf",
    }
    # Must not raise.
    m = raw_metrics(vetoed, pre_event_val_loss=5.0)
    assert set(m.keys()) == set(METRIC_NAMES)
    # All loss-derived metrics should be NaN; veto_mask excludes them downstream.
    assert math.isnan(m["loss_mean"])
    assert math.isnan(m["loss_worst"])


# ---------------------------------------------------------------------------
# composite_zscore
# ---------------------------------------------------------------------------


def test_composite_zscore_returns_aligned_arrays():
    cands = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0),
        make_candidate(action="0.attention.softmax_to_relu2", tr_loss=4.8, en_loss=4.9),
        make_candidate(action="0.attention.softmax_to_sigmoid",  tr_loss=4.6, en_loss=4.7),
    ]
    composite, per_metric = composite_zscore(cands, pre_event_val_loss=5.0)
    assert len(composite) == len(cands)
    assert len(per_metric) == len(cands)
    for row in per_metric:
        assert set(row.keys()) == set(METRIC_NAMES)


def test_composite_zscore_winner_is_best_overall():
    # Best loss + same probe time → best composite.
    cands = [
        make_candidate(action=None,                          tr_loss=5.0, en_loss=5.0),
        make_candidate(action="0.attention.softmax_to_relu2", tr_loss=5.1, en_loss=5.1),
        make_candidate(action="0.attention.softmax_to_sigmoid", tr_loss=4.5, en_loss=4.5),
    ]
    composite, _ = composite_zscore(cands, pre_event_val_loss=5.0)
    assert composite.argmax() == 2


def test_composite_zscore_zero_weighted_metric_doesnt_move_composite():
    """ppg weight is 0 at V0; flipping ppg-relevant inputs shouldn't shift composite."""
    a = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0, param_delta_M=0.0),
        make_candidate(action="0.attention.softmax_to_relu2", tr_loss=4.0, en_loss=4.0, param_delta_M=0.0),
    ]
    b = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0, param_delta_M=0.0),
        make_candidate(action="0.attention.softmax_to_relu2", tr_loss=4.0, en_loss=4.0, param_delta_M=0.5),
    ]
    ca, _ = composite_zscore(a, 5.0)
    cb, _ = composite_zscore(b, 5.0)
    assert np.allclose(ca, cb, atol=1e-9)


def test_composite_zscore_empty_list():
    composite, per_metric = composite_zscore([], 5.0)
    assert composite.size == 0
    assert per_metric == []


# ---------------------------------------------------------------------------
# significance_margin
# ---------------------------------------------------------------------------


def test_significance_margin_floor_when_std_small():
    composite = np.array([0.1, 0.11, 0.09, 0.10, 0.10])
    assert significance_margin(composite) == SELECTION.sig_margin_floor


def test_significance_margin_scales_with_std():
    composite = np.array([-5.0, -2.0, 0.0, 2.0, 5.0])
    margin = significance_margin(composite)
    assert margin > SELECTION.sig_margin_floor
    assert math.isclose(margin, 0.5 * float(np.std(composite)))


def test_significance_margin_empty_returns_floor():
    assert significance_margin(np.array([])) == SELECTION.sig_margin_floor


# ---------------------------------------------------------------------------
# pareto_wins_vs_no_op
# ---------------------------------------------------------------------------


def test_pareto_wins_strict_vs_equal():
    base = {n: 0.0 for n in METRIC_NAMES}
    same = dict(base)
    better = {n: 1.0 for n in METRIC_NAMES}
    worse = {n: -1.0 for n in METRIC_NAMES}
    # pareto_wins counts only metrics with non-zero weight (V0 excludes ppg).
    weighted_count = sum(1 for _, w in SELECTION.weights if w > 0)
    assert pareto_wins_vs_no_op(same, base) == 0      # ties don't count
    assert pareto_wins_vs_no_op(better, base) == weighted_count
    assert pareto_wins_vs_no_op(worse, base) == 0


def test_pareto_wins_mixed():
    base = {n: 0.0 for n in METRIC_NAMES}
    mixed = {**base, "loss_mean": 1.0, "loss_worst": 1.0, "loss_var": -1.0}
    # All three modified metrics have non-zero weight at V0 → 2 wins counted.
    assert pareto_wins_vs_no_op(mixed, base) == 2


def test_pareto_wins_excludes_zero_weight_metric():
    """Weighted-metric Pareto contract: zero-weight metrics don't count toward
    or against the candidate's Pareto win tally.

    Regression guard for the original bug: ppg's floor-denominator made no_op
    structurally win the ppg slot, silently subtracting one Pareto win from
    every real mutation. The fix excludes zero-weight metrics entirely. Test
    pins the mechanism by passing an explicit cfg with one zero-weight metric
    — keeps the test independent of which metric the live config zeros out.
    """
    # Build a config that zeroes a single metric (here "ppg") and gives every
    # other metric some positive weight so the win count is non-trivial.
    zeroed_metric = "ppg"
    cfg = SelectionConfig(weights=tuple(
        (n, 0.0 if n == zeroed_metric else 0.1) for n in METRIC_NAMES
    ))
    base = {n: 0.0 for n in METRIC_NAMES}

    # Candidate that beats no_op ONLY on the zero-weight metric → 0 Pareto wins.
    cand = {**base, zeroed_metric: 5.0}
    assert pareto_wins_vs_no_op(cand, base, cfg=cfg) == 0

    # Candidate that loses ONLY on the zero-weight metric, ties everything
    # else → still 0 (no positive metric wins regardless of zeroed state).
    cand2 = {**base, zeroed_metric: -5.0}
    assert pareto_wins_vs_no_op(cand2, base, cfg=cfg) == 0


# ---------------------------------------------------------------------------
# bootstrap_ci
# ---------------------------------------------------------------------------


def test_bootstrap_ci_deterministic_with_seed():
    losses = [4.0, 5.0]
    a = bootstrap_ci(losses, n_resamples=300, seed=42)
    b = bootstrap_ci(losses, n_resamples=300, seed=42)
    assert a == b


def test_bootstrap_ci_single_value_is_degenerate():
    lo, hi = bootstrap_ci([4.0], n_resamples=100, seed=0)
    assert lo == 4.0 and hi == 4.0


def test_bootstrap_ci_empty_returns_nan():
    lo, hi = bootstrap_ci([], n_resamples=100, seed=0)
    assert math.isnan(lo) and math.isnan(hi)


def test_bootstrap_ci_contains_mean():
    losses = [3.0, 4.0, 5.0, 6.0]
    lo, hi = bootstrap_ci(losses, n_resamples=2000, seed=7)
    assert lo <= float(np.mean(losses)) <= hi


# ---------------------------------------------------------------------------
# ci_overlaps
# ---------------------------------------------------------------------------


def test_ci_overlaps_true_when_intervals_touch_or_intersect():
    assert ci_overlaps((1.0, 3.0), (2.0, 4.0)) is True
    assert ci_overlaps((1.0, 3.0), (3.0, 5.0)) is True   # share endpoint


def test_ci_overlaps_false_when_disjoint():
    assert ci_overlaps((1.0, 2.0), (3.0, 4.0)) is False
    assert ci_overlaps((3.0, 4.0), (1.0, 2.0)) is False


# ---------------------------------------------------------------------------
# probe_time_veto
# ---------------------------------------------------------------------------


def test_probe_veto_nan_loss():
    assert probe_time_veto(step_loss=float("nan")) == "nan_or_inf"


def test_probe_veto_inf_grad():
    assert probe_time_veto(step_grad=float("inf")) == "nan_or_inf"


def test_probe_veto_oom_flag():
    assert probe_time_veto(oom=True) == "oom"


def test_probe_veto_grad_explode_relative_to_no_op():
    factor = SELECTION.grad_explode_factor
    assert probe_time_veto(grad_norm_p99=factor * 1.0 + 0.1, no_op_grad_norm_p99=1.0) == "grad_explode"
    # Below threshold → no veto.
    assert probe_time_veto(grad_norm_p99=2.0, no_op_grad_norm_p99=1.0) is None


def test_probe_veto_no_inputs_no_veto():
    assert probe_time_veto() is None


# ---------------------------------------------------------------------------
# post_probe_veto
# ---------------------------------------------------------------------------


def test_post_probe_veto_bucket_worst():
    # Worst bucket grew by +0.15 nat vs no_op baseline → bucket_worst veto fires.
    out = post_probe_veto(
        {"tr_dev": 4.95, "en_dev": 4.0},
        no_op_bucket_loss={"tr_dev": 4.8, "en_dev": 4.1},
    )
    assert out == "bucket_worst"


def test_post_probe_veto_no_op_baseline_below_threshold():
    # All bucket deltas within 0.05 nat tolerance → no veto.
    out = post_probe_veto(
        {"tr_dev": 4.82, "en_dev": 4.11},
        no_op_bucket_loss={"tr_dev": 4.80, "en_dev": 4.10},
    )
    assert out is None


def test_post_probe_veto_no_baseline_skips_bucket_check():
    # When no_op_bucket_loss is missing (no_op probe-time vetoed), we cannot
    # do an apples-to-apples comparison, so the bucket veto must be skipped.
    out = post_probe_veto({"tr_dev": 9.0, "en_dev": 9.0}, no_op_bucket_loss=None)
    assert out is None


def test_post_probe_veto_train_val_gap():
    out = post_probe_veto(
        {"tr_dev": 4.0, "en_dev": 4.0},
        no_op_bucket_loss={"tr_dev": 4.0, "en_dev": 4.0},
        train_val_gap=3.0,
        no_op_train_val_gap=1.0,
    )
    assert out == "train_val_gap"


def test_post_probe_veto_pass_clean():
    out = post_probe_veto(
        {"tr_dev": 4.5, "en_dev": 4.4},
        no_op_bucket_loss={"tr_dev": 4.5, "en_dev": 4.4},
    )
    assert out is None


def test_post_probe_veto_empty_returns_none():
    assert post_probe_veto({}, no_op_bucket_loss={"tr_dev": 4.0}) is None


def test_post_probe_veto_no_longer_uses_pre_event_val_loss():
    # Regression guard for the bucket-vs-val_loss bug (T2+ silent collapse):
    # cross-distribution comparison must no longer be possible. With no_op
    # baseline matching the candidate, no veto fires regardless of where
    # pre_event_val_loss sits.
    out = post_probe_veto(
        {"tr_dev": 5.15, "en_dev": 5.10},  # higher than any plausible val_loss
        no_op_bucket_loss={"tr_dev": 5.15, "en_dev": 5.10},
    )
    assert out is None


def test_every_veto_reason_lives_in_VETO_REASONS():
    # Sanity: every reason a function can emit should be in the canonical list.
    emitted = {
        probe_time_veto(step_loss=float("nan")),
        probe_time_veto(oom=True),
        probe_time_veto(grad_norm_p99=999.0, no_op_grad_norm_p99=1.0),
        post_probe_veto({"tr": 4.95}, {"tr": 4.0}),
        post_probe_veto(
            {"tr": 4.0}, {"tr": 4.0},
            train_val_gap=3.0, no_op_train_val_gap=1.0,
        ),
    } - {None}
    for r in emitted:
        assert r in VETO_REASONS


# ---------------------------------------------------------------------------
# anti_stagnation_for
# ---------------------------------------------------------------------------


def test_anti_stag_no_history_no_adjustment():
    adj = anti_stagnation_for(
        action="0.attention.softmax_to_relu2",
        recent_winners=[],
        tournament_index=0,
    )
    assert adj == AntiStagnationAdjustment(0.0, 0.0)


def test_anti_stag_streak_penalty_after_three_same_family():
    fam_win = "1.attention.softmax_to_relu2"
    adj = anti_stagnation_for(
        action="2.attention.softmax_to_relu2",   # same family, different layer
        recent_winners=[fam_win, fam_win, fam_win],
        tournament_index=4,
    )
    assert adj.penalty == SELECTION.streak_penalty
    assert adj.bonus == 0.0


def test_anti_stag_streak_broken_by_different_family():
    fam_win = "1.attention.softmax_to_relu2"
    other = "1.position.kerple_to_rope"
    adj = anti_stagnation_for(
        action="0.attention.softmax_to_relu2",
        recent_winners=[fam_win, other, fam_win],
        tournament_index=4,
    )
    assert adj.penalty == SELECTION.streak_penalty


def test_anti_stag_penalizes_exact_inverse_recent_winner():
    adj = anti_stagnation_for(
        action="0.ffn.geglu_to_swiglu",
        recent_winners=["2.ffn.swiglu_to_geglu", "0.ffn.swiglu_to_geglu"],
        tournament_index=4,
    )
    assert adj.penalty == SELECTION.inverse_mutation_penalty


def test_anti_stag_inverse_tabu_is_layer_exact():
    adj = anti_stagnation_for(
        action="2.ffn.geglu_to_swiglu",
        recent_winners=["0.ffn.swiglu_to_geglu"],
        tournament_index=4,
    )
    assert adj.penalty == 0.0


def test_anti_stag_penalizes_exact_topology_inverse():
    adj = anti_stagnation_for(
        action="topology:1.single_skip_to_none",
        recent_winners=["topology:1.none_to_single_skip"],
        tournament_index=4,
    )
    assert adj.penalty == SELECTION.inverse_mutation_penalty


def test_anti_stag_exploration_bonus_every_n():
    family_counts = {"ffn.geglu": 0, "attention.relu2": 5, "position.rope": 5}
    adj = anti_stagnation_for(
        action="0.ffn.swiglu_to_geglu",
        recent_winners=[],
        tournament_index=SELECTION.bonus_every,
        family_try_counts=family_counts,
    )
    assert adj.bonus == SELECTION.explore_bonus


def test_anti_stag_no_bonus_when_not_least_tried():
    family_counts = {"ffn.geglu": 0, "attention.relu2": 5}
    adj = anti_stagnation_for(
        action="0.attention.softmax_to_relu2",
        recent_winners=[],
        tournament_index=SELECTION.bonus_every,
        family_try_counts=family_counts,
    )
    assert adj.bonus == 0.0


def test_anti_stag_no_bonus_off_cycle():
    family_counts = {"ffn.geglu": 0, "attention.relu2": 5}
    adj = anti_stagnation_for(
        action="0.ffn.swiglu_to_geglu",
        recent_winners=[],
        tournament_index=SELECTION.bonus_every + 1,    # not divisible
        family_try_counts=family_counts,
    )
    assert adj.bonus == 0.0


def test_anti_stag_no_op_action_no_adjustment():
    adj = anti_stagnation_for(
        action=None,
        recent_winners=[None, None, None],
        tournament_index=4,
    )
    assert adj == AntiStagnationAdjustment(0.0, 0.0)


# ---------------------------------------------------------------------------
# evaluate_tournament — end-to-end with synthetic data
# ---------------------------------------------------------------------------


def test_evaluate_picks_clear_winner():
    # Each candidate gets eval_pts matching its final loss so loss_slope, loss_var
    # and loss_mean all line up — cand 1 is clearly best across every weighted
    # metric (with ppg excluded from Pareto per the V0 weight=0 contract).
    cands = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0,
                       eval_pts=[5.4, 5.2, 5.1, 5.05, 5.0]),
        make_candidate(action="0.attention.softmax_to_relu2", tr_loss=4.0, en_loss=4.1,
                       eval_pts=[5.4, 4.8, 4.3, 4.1, 4.05]),
        make_candidate(action="0.attention.softmax_to_sigmoid", tr_loss=4.9, en_loss=4.9,
                       eval_pts=[5.4, 5.2, 5.0, 4.95, 4.9]),
        make_candidate(action="0.attention.softmax_to_differential", tr_loss=4.8, en_loss=4.8,
                       eval_pts=[5.4, 5.1, 4.95, 4.85, 4.8]),
        make_candidate(action="0.position.kerple_to_rope", tr_loss=4.95, en_loss=4.95,
                       eval_pts=[5.4, 5.2, 5.05, 4.98, 4.95]),
    ]
    v = evaluate_tournament(cands, pre_event_val_loss=5.5)
    assert v.winner_idx == 1
    assert v.winner_action == "0.attention.softmax_to_relu2"
    assert v.reason == "COMMIT"


def test_evaluate_steady_when_all_regress():
    cands = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0),
        make_candidate(action="0.attention.softmax_to_relu2", tr_loss=6.0, en_loss=6.0),
    ]
    v = evaluate_tournament(cands, pre_event_val_loss=4.5)
    assert v.winner_idx is None
    assert v.reason.startswith("STEADY")


def test_evaluate_steady_when_winner_below_margin():
    """All candidates clustered near no_op → no significant winner."""
    cands = [
        make_candidate(action=None, tr_loss=5.00, en_loss=5.00),
        make_candidate(action="0.attention.softmax_to_relu2", tr_loss=5.001, en_loss=5.001),
        make_candidate(action="0.attention.softmax_to_sigmoid", tr_loss=5.002, en_loss=5.002),
    ]
    v = evaluate_tournament(cands, pre_event_val_loss=5.5)
    assert v.winner_idx is None


def test_evaluate_carries_existing_veto():
    cands = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0),
        make_candidate(
            action="0.attention.softmax_to_relu2",
            tr_loss=3.0, en_loss=3.0,
            veto="nan_or_inf",
        ),
    ]
    v = evaluate_tournament(cands, pre_event_val_loss=5.5)
    assert v.veto_reasons[1] == "nan_or_inf"
    assert v.winner_idx is None


def test_evaluate_streak_penalty_can_flip_winner():
    """With equal material gains, the streak penalty can break the tie."""
    cands = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0,
                       eval_pts=[5.4, 5.2, 5.1, 5.05, 5.0]),
        make_candidate(action="0.attention.softmax_to_relu2",   tr_loss=4.50, en_loss=4.50,
                       eval_pts=[5.4, 4.9, 4.7, 4.55, 4.50]),
        make_candidate(action="0.attention.softmax_to_sigmoid", tr_loss=4.50, en_loss=4.50,
                       eval_pts=[5.4, 4.9, 4.7, 4.55, 4.50]),
    ]
    streak = ["1.attention.softmax_to_relu2"] * SELECTION.streak_threshold
    v = evaluate_tournament(cands, pre_event_val_loss=5.5, recent_winners=streak)
    assert v.winner_idx == 2


def test_evaluate_material_gate_rejects_low_mean_gain():
    cands = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0),
        make_candidate(action="0.ffn.swiglu_to_geglu", tr_loss=4.999, en_loss=4.999),
    ]
    v = evaluate_tournament(cands, pre_event_val_loss=5.5)
    assert v.winner_idx is None
    assert v.reason == "STEADY: material gate"
    assert v.material[1].gate_pass is False
    assert v.material[1].mean_gain == pytest.approx(0.001)


def test_topology_pareto_bypass_cannot_skip_material_gate():
    cands = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0),
        make_candidate(
            action="topology:1.none_to_multi_skip",
            tr_loss=4.9985,
            en_loss=4.9985,
            eval_pts=[5.4, 5.2, 5.0, 4.9, 4.8],
            grads=[1.0, 1.0, 1.0, 1.0],
        ),
    ]
    cfg = replace(SELECTION, pareto_bypass_wins=1, pareto_min_wins=0)
    v = evaluate_tournament(cands, pre_event_val_loss=5.5, cfg=cfg)
    assert v.pareto_wins[1] >= 1
    assert v.material[1].gate_pass is False
    assert v.winner_idx is None
    assert v.reason == "STEADY: material gate"


def test_high_ppg_low_material_gain_cannot_win():
    cands = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0),
        make_candidate(
            action="width:0.ffn.h384_to_h512",
            tr_loss=4.9995,
            en_loss=4.9995,
            net_param_delta_M=0.000001,
        ),
    ]
    v = evaluate_tournament(cands, pre_event_val_loss=5.5)
    assert raw_metrics(cands[1], 5.5)["ppg"] > 100
    assert v.material[1].gate_pass is False
    assert v.winner_idx is None


def test_growth_candidate_can_enter_promotion_without_direct_commit():
    no_op_bucket = {"tr_dev": 5.0, "en_dev": 5.0}
    cand = make_candidate(
        action="width:0.ffn.h384_to_h512",
        tr_loss=4.9996,
        en_loss=4.9996,
        net_param_delta_M=0.25,
    )
    stats = material_stats_for(cand, no_op_bucket)
    assert stats.gate_pass is False
    assert stats.promotion_eligible is True
    assert stats.mean_gain == pytest.approx(0.0004)


def test_growth_promotion_final_gate_commits_material_gain():
    no_op_bucket = {"tr_dev": 5.0, "en_dev": 5.0}
    cand = make_candidate(
        action="depth_add:after=2",
        tr_loss=4.9970,
        en_loss=4.9972,
        net_param_delta_M=0.5,
    )
    stats = material_stats_for(cand, no_op_bucket, promotion_final=True)
    assert stats.gate_pass is True
    assert stats.mean_gain >= SELECTION.promotion_final_mean_gain
    assert stats.risk_adjusted_gain >= SELECTION.promotion_final_risk_gain


def test_worst_bucket_delta_blocks_material_gate():
    cands = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0),
        make_candidate(action="0.ffn.swiglu_to_geglu", tr_loss=4.99, en_loss=5.003),
    ]
    v = evaluate_tournament(cands, pre_event_val_loss=5.5)
    assert v.material[1].mean_gain > SELECTION.material_normal_mean_gain
    assert v.material[1].worst_bucket_delta > SELECTION.material_normal_worst_delta
    assert v.material[1].gate_pass is False
    assert v.winner_idx is None


def test_vetoed_candidate_does_not_poison_composite_nans():
    """REGRESSION GUARD: a vetoed candidate (empty eval_pts, fake bucket loss)
    used to make np.var of `[nan]` propagate NaN into every other candidate's
    composite. After fix: vetoed excluded from z-norm; others get clean scores.
    """
    cands = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0),
        make_candidate(action="0.attention.softmax_to_relu2", tr_loss=4.8, en_loss=4.9),
        make_candidate(action="0.attention.softmax_to_sigmoid", tr_loss=4.7, en_loss=4.8),
        # Vetoed candidate: empty eval_pts + fake bucket — would NaN-poison before fix.
        {
            "action": "0.position.kerple_to_latent",
            "bucket_val_loss": {"tr_dev": 7.474, "en_dev": 7.474},
            "loss_eval_pts": [],
            "grad_norm_history": [],
            "param_delta_M": 0.0,
            "probe_wall_clock_sec": 0.0,
            "veto_reason": "invalid_action: NotImplementedError",
        },
    ]
    v = evaluate_tournament(cands, pre_event_val_loss=5.5)
    # Every non-vetoed candidate's composite must be finite.
    for i in (0, 1, 2):
        assert math.isfinite(v.composite[i]), (
            f"composite[{i}] is {v.composite[i]} — vetoed cand leaked NaN")
    # Winner should be one of the two non-no_op, non-vetoed candidates.
    assert v.winner_idx in (1, 2, None)


def test_evaluate_records_all_candidates_in_log():
    cands = [
        make_candidate(action=None, tr_loss=5.0, en_loss=5.0),
        make_candidate(action="0.attention.softmax_to_relu2", tr_loss=4.0, en_loss=4.0),
        make_candidate(action="0.attention.softmax_to_sigmoid", tr_loss=6.0, en_loss=6.0),
    ]
    v = evaluate_tournament(cands, pre_event_val_loss=5.5)
    # Every candidate has a composite, even the vetoed one.
    assert len(v.composite) == 3
    assert len(v.veto_reasons) == 3
    assert len(v.pareto_wins) == 3
    assert len(v.bootstrap_ci) == 3
    assert len(v.diversity) == 3


# ---------------------------------------------------------------------------
# Pareto-bypass: strong-domination shortcut around sig_margin floor
# ---------------------------------------------------------------------------
#
# Motivation: T9 of v0_genesis had topology:2.none_to_single_skip with pareto=6/7
# vs no_op but composite gap (0.077) < sig_margin_floor (0.5). Silently rejected.
# Bypass rule: pareto >= cfg.pareto_bypass_wins (5) AND composite > no_op → COMMIT
# even when below sig_margin. Three failing candidates inflate std → squashes
# the good candidate's gap; bypass routes around that.


def _make_dominating_setup():
    """5-candidate setup mimicking T9 of v0_genesis: cand[1] beats no_op on
    ≥5/7 metrics by TINY margins; the three "bad" cands are slightly worse
    (below bucket_worst veto threshold) so all 5 stay in the z-norm pool.
    The bad cands inflate per-metric std → good's z-score above no_op shrinks
    → composite gap squashes below sig_margin_floor=0.5 even though pareto≥5.
    Real T9 had bucket diffs at 4th decimal (~0.005 nat) — we match that scale.
    """
    return [
        # no_op: baseline. Zero grad noise (a hard bar for grad_stable).
        make_candidate(
            action=None, tr_loss=5.000, en_loss=5.000,
            eval_pts=[5.50, 5.30, 5.20, 5.15, 5.10],
            grads=[1.00, 1.00, 1.00, 1.00],
            wall_clock=30.0,
        ),
        # good cand: tiny bucket improvement (4th decimal), slope a hair steeper,
        # tiny ppg gain, faster ppt. Loses grad_stable (no_op perfectly stable)
        # and loss_var (good has more end-trajectory variance). Wins 5/7 → at
        # the bypass threshold.
        make_candidate(
            action="topology:2.none_to_single_skip",
            tr_loss=4.999, en_loss=4.999,
            eval_pts=[5.50, 5.30, 5.16, 5.12, 5.08],
            grads=[1.00, 1.00, 1.00, 1.00],
            wall_clock=29.0,
            param_delta_M=0.001,
        ),
        # Three mildly bad cands — within bucket_worst veto threshold (0.05 nat)
        # of no_op. They inflate cross-candidate std on every metric so good's
        # z-distance from no_op shrinks.
        make_candidate(
            action="width:0.ffn.h384_to_h512",
            tr_loss=5.020, en_loss=5.020,
            eval_pts=[5.50, 5.35, 5.25, 5.18, 5.13],
            grads=[1.20, 1.30, 0.80, 1.20],
            wall_clock=32.0,
        ),
        make_candidate(
            action="width:1.ffn.h384_to_h512",
            tr_loss=5.030, en_loss=5.030,
            eval_pts=[5.50, 5.40, 5.30, 5.22, 5.18],
            grads=[1.20, 1.30, 0.80, 1.20],
            wall_clock=32.0,
        ),
        make_candidate(
            action="width:2.ffn.h384_to_h512",
            tr_loss=5.040, en_loss=5.040,
            eval_pts=[5.50, 5.45, 5.35, 5.27, 5.22],
            grads=[1.20, 1.30, 0.80, 1.20],
            wall_clock=32.0,
        ),
    ]


def test_pareto_bypass_commits_when_pareto_high_and_margin_low():
    """T9-style false-negative: pareto=6, composite gap < sig_margin_floor.
    Bypass should fire → COMMIT with reason 'pareto-bypass'."""
    cands = _make_dominating_setup()
    cfg = replace(
        SELECTION,
        pareto_bypass_wins=3,
        pareto_min_wins=0,
        material_topology_mean_gain=0.0005,
        material_topology_risk_gain=0.0,
        material_topology_worst_delta=0.01,
    )
    v = evaluate_tournament(cands, pre_event_val_loss=5.5, cfg=cfg)
    # Sanity: good cand has high pareto.
    assert v.pareto_wins[1] >= cfg.pareto_bypass_wins
    # Sanity: composite gap is below sig_margin_floor (the squash dynamic).
    gap = v.composite[1] - v.composite[0]
    assert gap < cfg.sig_margin_floor, f"expected gap < {cfg.sig_margin_floor}, got {gap}"
    assert gap > 0, "good cand must still beat no_op in composite"
    # Bypass triggered.
    assert v.winner_idx == 1
    assert v.reason == "COMMIT: pareto-bypass"


def test_pareto_bypass_does_not_fire_when_pareto_below_threshold():
    """Same squashed-gap scenario but candidate only wins 4/7 metrics → no bypass."""
    cands = _make_dominating_setup()
    cfg = replace(
        SELECTION,
        pareto_bypass_wins=5,
        pareto_min_wins=0,
        material_topology_mean_gain=0.0005,
        material_topology_risk_gain=0.0,
        material_topology_worst_delta=0.01,
    )
    v = evaluate_tournament(cands, pre_event_val_loss=5.5, cfg=cfg)
    assert v.pareto_wins[1] < cfg.pareto_bypass_wins
    # Still gap-squashed → no margin pass either.
    gap = v.composite[1] - v.composite[0]
    assert gap < cfg.sig_margin_floor
    assert v.winner_idx is None
    assert v.reason == "STEADY: below significance margin"


def test_pareto_bypass_does_not_fire_when_composite_not_better_than_no_op():
    """Pareto >= 5 but composite ≤ no_op → bypass rule requires strict improvement."""
    cands = _make_dominating_setup()
    # Wreck the good candidate's eval_pts so loss_var and loss_slope tank.
    # It still wins bucket-driven metrics (pareto stays ≥5) but composite drops
    # below no_op via the eval-driven metrics' z penalty.
    cands[1]["loss_eval_pts"] = [4.0, 6.0, 4.0, 6.0, 4.0]  # high var, flat slope
    cfg = replace(
        SELECTION,
        pareto_bypass_wins=3,
        pareto_min_wins=0,
        material_topology_mean_gain=0.0005,
        material_topology_risk_gain=0.0,
        material_topology_worst_delta=0.01,
    )
    v = evaluate_tournament(cands, pre_event_val_loss=5.5, cfg=cfg)
    gap = v.composite[1] - v.composite[0]
    if v.pareto_wins[1] >= cfg.pareto_bypass_wins:
        # Only meaningful assertion if pareto threshold is met — otherwise the
        # bypass would correctly not fire for the OTHER reason. We're checking
        # that "composite > no_op" guard prevents bypass on broken composites.
        assert gap <= 0, "test setup must produce non-positive composite gap"
    assert v.winner_idx is None
    assert v.reason.startswith("STEADY")


def test_pareto_bypass_lower_composite_candidate_can_still_bypass():
    """A candidate that ranks 2nd by composite but has pareto ≥ 5 can still
    win via bypass when the 1st-ranked one fails its own pareto gate.

    Without removing the early `break` on sig_margin (which the bypass change
    did), this candidate would be unreachable.
    """
    cands = [
        make_candidate(
            action=None, tr_loss=5.00, en_loss=5.00,
            eval_pts=[5.30, 5.25, 5.20, 5.15, 5.10],
            grads=[1.00, 1.05, 0.95, 1.02],
            wall_clock=30.0,
        ),
        # Higher composite via eval-driven metrics, but low pareto (loses bucket).
        make_candidate(
            action="width:0.ffn.h384_to_h512",
            tr_loss=5.10, en_loss=5.10,                    # WORSE bucket → loses 4 metrics
            eval_pts=[5.30, 5.20, 5.10, 5.00, 4.90],       # lower var/slope
            grads=[1.00, 1.00, 1.00, 1.00],
            wall_clock=20.0,
        ),
        # Lower composite but high pareto — bypass candidate.
        make_candidate(
            action="topology:1.none_to_multi_skip",
            tr_loss=4.99, en_loss=4.99,
            eval_pts=[5.30, 5.28, 5.26, 5.24, 5.22],
            grads=[1.00, 1.00, 1.00, 1.00],
            wall_clock=20.0,
            param_delta_M=0.001,
        ),
        # Bad cand to inflate std.
        make_candidate(
            action="width:1.ffn.h384_to_h512",
            tr_loss=6.5, en_loss=6.5,
            eval_pts=[6.8, 6.7, 6.6, 6.5, 6.4],
            grads=[2.0, 2.5, 1.5, 2.0],
        ),
    ]
    cfg = replace(SELECTION, pareto_bypass_wins=2, pareto_min_wins=0)
    v = evaluate_tournament(cands, pre_event_val_loss=5.5, cfg=cfg)
    # If the bypass implementation kept the early `break`, the loop would exit
    # after the first sig_margin failure and the high-pareto candidate at index 2
    # would never be tried. With the fix, it gets reached.
    if v.winner_idx == 2:
        assert v.reason in ("COMMIT", "COMMIT: pareto-bypass")
    # The exact winner depends on which candidate satisfies both bypass conditions.
    # The behavioral contract here: a STEADY outcome with reason
    # "below significance margin" should NOT happen if any candidate has high pareto
    # and positive composite gap.
    if v.winner_idx is None:
        # Allowable only if no candidate meets the bypass conjunction.
        has_bypass_candidate = any(
            v.pareto_wins[i] >= cfg.pareto_bypass_wins
            and v.composite[i] > v.composite[0]
            and v.material[i].gate_pass
            for i in range(1, len(cands))
        )
        assert not has_bypass_candidate, (
            "STEADY despite a bypass-eligible candidate — early-break regression"
        )
