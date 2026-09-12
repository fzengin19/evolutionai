"""The trajectory probe's contract, in the parts that fail quietly.

Three of these guard a mistake that would produce a plausible number rather
than an error: a schedule that is not the long one (so the run is not the
prefix it claims to be), an extension rule whose comparison steps are not
probed (so it can never fire), and an obj/rel ratio that reads 0 where it
should read `n/a`.
"""

from __future__ import annotations

import collections
import json

import pytest
from evolutionai.training.schedule.wsd import Wsd

from binding_microscope import instrument, trajectory


def _write(path, rows) -> None:
    with open(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _record(condition, facts_per_scene, distance, pair_id, member):
    return {
        "condition": condition, "facts_per_scene": facts_per_scene,
        "distance": distance, "pair_id": pair_id, "member": member,
        "tokens": [1, 2, 3],
    }


def _corpus(path, *, pairs=120, condition="seen", extra_condition="novel_combination"):
    rows = []
    for pair_id in range(pairs):
        for facts_per_scene, distance in trajectory.PROBE_SHAPES:
            for member in (0, 1):
                rows.append(_record(condition, facts_per_scene, distance, pair_id, member))
                rows.append(_record(extra_condition, facts_per_scene, distance,
                                    pair_id, member))
    _write(path, rows)


# --- the load-bearing one: section 2 -----------------------------------------

def the_probe_run_uses_the_long_schedule_so_it_is_a_prefix():
    """Steps 0-2000 must carry the 20,000-step run's learning rate, exactly."""
    long_run = Wsd(max_lr=1e-3, warmup=instrument.WARMUP_STEPS,
                   plateau_end=instrument.PLATEAU_END,
                   total_steps=instrument.TOTAL_STEPS)
    for step in range(0, trajectory.BASE_STEPS + 1):
        assert long_run.lr_at(step) == pytest.approx(
            1e-3 if step >= instrument.WARMUP_STEPS else 1e-3 * step / instrument.WARMUP_STEPS)


def a_shortened_schedule_is_a_different_trajectory_and_the_test_says_how():
    """`total_steps=2000` defaults `plateau_end` to 1600 and decays early."""
    shortened = Wsd(max_lr=1e-3, warmup=instrument.WARMUP_STEPS,
                    total_steps=trajectory.BASE_STEPS)
    assert shortened.plateau_end == 1600
    long_run = Wsd(max_lr=1e-3, warmup=instrument.WARMUP_STEPS,
                   plateau_end=instrument.PLATEAU_END,
                   total_steps=instrument.TOTAL_STEPS)
    assert shortened.lr_at(1800) < long_run.lr_at(1800)
    assert shortened.lr_at(2000) == 0.0


def test_the_probe_run_uses_the_long_schedule_so_it_is_a_prefix():
    the_probe_run_uses_the_long_schedule_so_it_is_a_prefix()


def test_a_shortened_schedule_is_a_different_trajectory():
    a_shortened_schedule_is_a_different_trajectory_and_the_test_says_how()


# --- the schedule can actually fire the extension rule ------------------------

def test_the_extension_comparison_steps_are_probed():
    """A rule whose two steps are not measured can never fire, and would say so
    nowhere: `needs_extension` would return False for a missing step forever."""
    assert trajectory.EXTENSION_FROM in trajectory.SCHEDULE
    assert trajectory.EXTENSION_TO in trajectory.SCHEDULE
    assert 0 in trajectory.SCHEDULE
    assert trajectory.SCHEDULE[-1] == trajectory.BASE_STEPS
    assert len(set(trajectory.SCHEDULE)) == len(trajectory.SCHEDULE)


# --- selection: section 4 ------------------------------------------------------

def test_select_takes_whole_pairs_of_the_named_condition_in_file_order(tmp_path):
    path = tmp_path / "dev.jsonl"
    _corpus(path)
    picked = trajectory.select(path, "seen")
    assert len(picked) == len(trajectory.PROBE_SHAPES) * trajectory.PAIRS_PER_SHAPE * 2
    assert all(record["condition"] == "seen" for _, record in picked)
    seen = {}
    for _index, record in picked:
        key = ((record["facts_per_scene"], record["distance"]), record["pair_id"])
        seen.setdefault(key, set()).add(record["member"])
    assert all(members == {0, 1} for members in seen.values()), "a half pair was kept"
    for shape in trajectory.PROBE_SHAPES:
        ids = sorted(pair for (found, pair) in seen if found == shape)
        assert ids == list(range(trajectory.PAIRS_PER_SHAPE)), "not file order"


def test_select_is_deterministic(tmp_path):
    path = tmp_path / "dev.jsonl"
    _corpus(path)
    first = [index for index, _ in trajectory.select(path, "seen")]
    second = [index for index, _ in trajectory.select(path, "seen")]
    assert first == second


def test_select_refuses_a_file_that_cannot_fill_a_shape(tmp_path):
    path = tmp_path / "dev.jsonl"
    _corpus(path, pairs=3)
    with pytest.raises(ValueError, match="not enough complete pairs"):
        trajectory.select(path, "seen")


def test_a_half_pair_is_dropped_rather_than_counted(tmp_path):
    path = tmp_path / "dev.jsonl"
    rows = []
    for pair_id in range(trajectory.PAIRS_PER_SHAPE + 5):
        for facts_per_scene, distance in trajectory.PROBE_SHAPES:
            members = (0,) if pair_id == 0 else (0, 1)
            for member in members:
                rows.append(_record("seen", facts_per_scene, distance, pair_id, member))
    _write(path, rows)
    picked = trajectory.select(path, "seen")
    assert all(record["pair_id"] != 0 for _, record in picked)
    assert len(picked) == len(trajectory.PROBE_SHAPES) * trajectory.PAIRS_PER_SHAPE * 2


# --- the obj/rel floor: section 5 ----------------------------------------------

def test_below_the_floor_the_ratio_is_n_a_and_not_zero():
    thin = trajectory._with_ratio(
        {"n": 200, "n_model_wrong": trajectory.WRONG_FLOOR - 1,
         "on_relation": 3, "on_object": 20, "on_neither": 26})
    assert thin["obj_over_rel"] is None
    assert thin["on_object"] == 20, "the counts survive; only the ratio is withheld"


def test_at_the_floor_the_ratio_is_reported():
    thick = trajectory._with_ratio(
        {"n": 400, "n_model_wrong": trajectory.WRONG_FLOOR,
         "on_relation": 10, "on_object": 20, "on_neither": 20})
    assert thick["obj_over_rel"] == pytest.approx(2.0)


def test_no_relation_errors_is_n_a_rather_than_infinity():
    none_on_relation = trajectory._with_ratio(
        {"n": 400, "n_model_wrong": 100, "on_relation": 0,
         "on_object": 60, "on_neither": 40})
    assert none_on_relation["obj_over_rel"] is None


def test_pooled_objrel_sums_counts_before_dividing():
    shapes = {
        "F4/d2": {"n": 100, "n_model_wrong": 30, "on_relation": 5,
                  "on_object": 10, "on_neither": 15},
        "F6/d2": {"n": 100, "n_model_wrong": 40, "on_relation": 5,
                  "on_object": 30, "on_neither": 5},
    }
    pooled = trajectory.pooled_objrel(shapes)
    assert pooled["n_model_wrong"] == 70
    assert pooled["obj_over_rel"] == pytest.approx(40 / 10)


# --- the extension rule: section 6 ---------------------------------------------

def _point(step, **accuracies):
    return {"step": step, "sets": {
        name: {"pooled": {"u_scene_accuracy": accuracy, "pair_flip": 0.5}}
        for name, accuracy in accuracies.items()}}


def test_movement_over_the_threshold_on_any_set_extends_the_run():
    points = [_point(1500, train_exact=0.50, dev_seen=0.50, dev_novel=0.50),
              _point(2000, train_exact=0.50, dev_seen=0.50, dev_novel=0.53)]
    decision = trajectory.needs_extension(points)
    assert decision["extend"] is True
    assert decision["moves"]["dev_novel"]["fires"] is True
    assert decision["moves"]["train_exact"]["fires"] is False


def test_movement_under_the_threshold_does_not_extend():
    points = [_point(1500, train_exact=0.50, dev_seen=0.50, dev_novel=0.50),
              _point(2000, train_exact=0.515, dev_seen=0.49, dev_novel=0.50)]
    assert trajectory.needs_extension(points)["extend"] is False


def test_a_move_that_is_exactly_the_threshold_does_not_extend():
    """`0.52 - 0.50` is 0.020000000000000018, so a strict `>` would extend on a
    move that IS the threshold. Which runs get 5,000 steps may not depend on
    which two floats happened to subtract."""
    points = [_point(1500, dev_novel=0.50), _point(2000, dev_novel=0.52)]
    assert trajectory.needs_extension(points)["extend"] is False


def test_the_rule_is_symmetric_so_a_fall_extends_too():
    points = [_point(1500, dev_novel=0.60), _point(2000, dev_novel=0.50)]
    assert trajectory.needs_extension(points)["extend"] is True


def test_pair_flip_alone_can_fire_the_rule():
    early = _point(1500, dev_novel=0.50)
    late = _point(2000, dev_novel=0.50)
    late["sets"]["dev_novel"]["pooled"]["pair_flip"] = 0.60
    assert trajectory.needs_extension([early, late])["extend"] is True


def test_a_missing_comparison_step_does_not_silently_extend():
    decision = trajectory.needs_extension([_point(2000, dev_novel=0.5)])
    assert decision["extend"] is False
    assert "not both probed" in decision["reason"]


# --- the prefix check: section 7 -----------------------------------------------

def test_the_prefix_check_reports_and_never_gates():
    reference = [2.5, 2.3, 2.2, 2.1]
    within = trajectory.prefix_check([2.5, 2.31, 2.18, 2.12], reference)
    assert within["within_tolerance"] is True
    assert within["gating"] is False
    assert within["max_abs_delta"] == pytest.approx(0.02)

    outside = trajectory.prefix_check([2.5, 2.3, 2.2, 2.9], reference)
    assert outside["within_tolerance"] is False
    assert outside["gating"] is False, "outside the tolerance is a finding, not a stop"


def test_the_prefix_check_compares_only_the_steps_both_curves_have():
    checked = trajectory.prefix_check([2.5, 2.3], [2.5, 2.3, 2.2, 2.1] * 5)
    assert checked["points"] == 2


# --- the unpaired training split: section 11 -----------------------------------

def _unpaired(path, *, records=600, condition="seen"):
    """`training.jsonl`'s real shape: every record `member 0`, its own pair_id."""
    rows = []
    pair_id = 0
    for _ in range(records):
        for facts_per_scene, distance in trajectory.PROBE_SHAPES:
            rows.append(_record(condition, facts_per_scene, distance, pair_id, 0))
            pair_id += 1
    _write(path, rows)


def test_the_training_split_is_selected_by_record_because_it_has_no_pairs(tmp_path):
    path = tmp_path / "training.jsonl"
    _unpaired(path)
    picked = trajectory.select(path, "seen", paired=False)
    assert len(picked) == len(trajectory.PROBE_SHAPES) * trajectory.RECORDS_PER_SHAPE
    per_shape = collections.Counter(
        (record["facts_per_scene"], record["distance"]) for _, record in picked)
    assert set(per_shape) == set(trajectory.PROBE_SHAPES)
    assert set(per_shape.values()) == {trajectory.RECORDS_PER_SHAPE}, "composition not matched"


def test_the_paired_rule_would_select_nothing_from_the_training_split(tmp_path):
    """The bug section 11 corrects: it fails loudly rather than probing on air."""
    path = tmp_path / "training.jsonl"
    _unpaired(path)
    with pytest.raises(ValueError, match="not enough complete pairs"):
        trajectory.select(path, "seen", paired=True)


def test_the_unpaired_selection_is_deterministic_and_in_file_order(tmp_path):
    path = tmp_path / "training.jsonl"
    _unpaired(path)
    first = [index for index, _ in trajectory.select(path, "seen", paired=False)]
    assert first == [index for index, _ in trajectory.select(path, "seen", paired=False)]
    by_shape = collections.defaultdict(list)
    for index, record in trajectory.select(path, "seen", paired=False):
        by_shape[(record["facts_per_scene"], record["distance"])].append(index)
    assert all(rows == sorted(rows) for rows in by_shape.values())


def test_a_split_without_pairs_reports_pair_flip_as_n_a_not_zero():
    per_shape = {"seen/F4/d2": {"n": 200, "pairs": 0, "u_scene_accuracy": 0.4,
                                "pair_flip": float("nan"), "u_full_top3": 0.9}}
    pooled = trajectory._pool(per_shape, {"F4/d2": {
        "n": 200, "n_model_wrong": 120, "on_relation": 30,
        "on_object": 60, "on_neither": 30}})
    assert pooled["pair_flip"] is None
    assert pooled["u_scene_accuracy"] == pytest.approx(0.4)


def test_the_extension_rule_skips_a_metric_the_split_cannot_carry():
    early = _point(1500, train_exact=0.50)
    late = _point(2000, train_exact=0.50)
    for point in (early, late):
        point["sets"]["train_exact"]["pooled"]["pair_flip"] = None
    decision = trajectory.needs_extension([early, late])
    assert decision["extend"] is False
    assert decision["moves"]["train_exact"]["metrics_read"] == ["u_scene_accuracy"]


def test_accuracy_alone_still_fires_on_a_split_without_pairs():
    early = _point(1500, train_exact=0.50)
    late = _point(2000, train_exact=0.60)
    for point in (early, late):
        point["sets"]["train_exact"]["pooled"]["pair_flip"] = None
    assert trajectory.needs_extension([early, late])["extend"] is True
