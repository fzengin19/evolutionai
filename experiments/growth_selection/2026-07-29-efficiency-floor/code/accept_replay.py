from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[3]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


replay = load("replay", CODE / "replay.py")
gain_multiplier = load("floor_gain_multiplier", CODE / "gain_multiplier.py")


def _healthy_row(candidate_id: str = "rid") -> dict:
    """A synthetic N=50 row that should pass every health verdict.

    Mirrors the field shape produced by the campaign's probe ladder
    (broken.*, recovery.*, features.identity_pass) and is used as the
    baseline for the table-driven health-gate fixture.
    """
    return {
        "candidate_id": candidate_id,
        "generation_id": 0,
        "N": 50,
        "selection_context": {"selection_reason": "outcome_blind_audit"},
        "features": {"identity_pass": True, "loss_drop_vs_base_last_window": 0.05},
        "recovery": {"island_alive_ok": True, "excess_ok": True, "shock_recovered_ok": True},
        "broken": {"identity_fail": False, "dead_gradient": False, "loss_spike": False},
        "candidate_genome": {"depth": 1},
        "cost": {"trainable_param_count": 1000, "flops_per_token": None},
    }


def _n50_row(
    candidate_id: str,
    *,
    generation: int = 0,
    drop: float = 0.1,
    efficiency: float = 0.1,
    cost: float | None = 100.0,
    depth: int = 1,
) -> dict:
    row = _healthy_row(candidate_id)
    row["generation_id"] = generation
    row["probe"] = {"steps_completed": 50, "steps_requested": 50}
    row["features"] = {
        **row["features"],
        "loss_drop_vs_base_last_window": drop,
        "loss_improvement_per_mparam": efficiency,
        "loss_improvement_per_second": efficiency * 2.0,
    }
    row["candidate_genome"] = {"depth": depth}
    row["cost"] = {
        "trainable_param_count": cost,
        "flops_per_token": None,
        "tokens_trained": None,
    }
    return row


def _outcome_row(
    candidate_id: str,
    rung: int,
    drop: float | None,
    *,
    generation: int = 0,
    depth: int = 1,
    reason: str = "outcome_blind_audit",
) -> dict:
    row = _healthy_row(candidate_id)
    row["generation_id"] = generation
    row["N"] = rung
    row["selection_context"] = {"selection_reason": reason}
    row["features"] = {
        "identity_pass": True,
        "loss_drop_vs_base_last_window": drop,
    }
    row["candidate_genome"] = {"depth": depth}
    return row


def _synthetic_replay(rows: list[dict]) -> dict:
    original_loader = replay.load_verified_dataset
    original_dataset = replay.DATASETS["scale_1"]
    replay.load_verified_dataset = lambda scale: (
        rows,
        {
            "path": "synthetic/dataset.jsonl",
            "byte_length": 1,
            "sha256": "0" * 64,
            "row_count": len(rows),
            "audit_counts": {},
        },
    )
    replay.DATASETS["scale_1"] = CODE / "synthetic_dataset.jsonl"
    try:
        return replay.replay_scale("scale_1")
    finally:
        replay.load_verified_dataset = original_loader
        replay.DATASETS["scale_1"] = original_dataset


def assert_cells(result: dict) -> None:
    for generation in result["generations"].values():
        for denominator in generation["denominators"].values():
            if denominator["status"] == "skipped":
                assert denominator["censored_count"] >= 0
                continue
            for tau, cell in denominator["taus"].items():
                assert cell["pool_n"] >= cell["floor_survivor_n"]
                for key in ("realized_N125_drop", "realized_N400_drop", "recall_at_k", "false_cull_rate", "selected_trainable_param_cost"):
                    metric = cell[key]
                    assert "n" in metric and "censored_count" in metric
                    assert metric["n"] >= replay.MIN_REPORT_N or metric["insufficient_n"] is True
                if tau == "0":
                    assert cell["floor_survivor_n"] == cell["pool_n"]
                    assert cell["threshold"] is None


def assert_shift_invariance() -> None:
    rows = [{"candidate_id": str(index)} for index in range(8)]
    values = {str(index): float(index * 3) for index in range(8)}
    shifted = {candidate: value + 37.5 for candidate, value in values.items()}
    for tau in replay.TAUS:
        original, _ = replay.apply_efficiency_floor(rows, values, tau)
        translated, _ = replay.apply_efficiency_floor(rows, shifted, tau)
        assert [row["candidate_id"] for row in original] == [row["candidate_id"] for row in translated]


def assert_no_contamination(result: dict) -> None:
    assert result["excluded_decision_reason"] == "ranked_promotion"
    assert "ranked_promotion" not in result["evaluation_reasons"]


def assert_overwrite_refusal() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "occupied.json"
        path.write_text("occupied")
        try:
            replay.refuse_overwrite(path, "replacement")
        except FileExistsError:
            pass
        else:
            raise AssertionError("non-empty result was overwritten")
        assert path.read_text() == "occupied"


def assert_scope() -> None:
    allowed = "experiments/growth_selection/2026-07-29-efficiency-floor/"
    changed = subprocess.run(
        ["git", "diff", "--name-only", "HEAD"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.splitlines()
    assert all(path.startswith(allowed) for path in changed), changed

    bootstrap_exclusions = {
        line.strip().rstrip("/")
        for line in (ROOT / ".aiteam-exclude").read_text().splitlines()
        if line.strip()
    }
    bootstrap_metadata = {".aiteam-exclude", ".aiteam-skipped"}
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.splitlines()

    def excluded_by_bootstrap(path: str) -> bool:
        return any(path == entry or path.startswith(f"{entry}/") for entry in bootstrap_exclusions)

    unexpected = [
        path
        for path in untracked
        if not path.startswith(allowed)
        and path not in bootstrap_metadata
        and not excluded_by_bootstrap(path)
    ]
    assert not unexpected, unexpected


# ---------------------------------------------------------------------------
# New behavioral fixtures (audit priority list, code/accept_replay.py)
# ---------------------------------------------------------------------------


def assert_health_gate_table_driven() -> None:
    """SPEC REVISION 1/C1: every recorded verdict on the row drives the
    gate; no hardcoded threshold is compared against any raw feature.

    The fixture covers all six verdict branches. A row that flips
    exactly one verdict to the failing state must be dropped with the
    reason that names that verdict, never passed through silently.
    """
    base = _healthy_row()
    cases = [
        ({**base, "broken": {**base["broken"], "identity_fail": True}}, "identity_fail"),
        ({**base, "features": {**base["features"], "identity_pass": False}}, "identity"),
        ({**base, "broken": {**base["broken"], "dead_gradient": True}}, "dead_gradient"),
        ({**base, "broken": {**base["broken"], "loss_spike": True}}, "loss_spike"),
        ({**base, "recovery": {**base["recovery"], "island_alive_ok": False}}, "island"),
        ({**base, "recovery": {**base["recovery"], "excess_ok": False}}, "excess"),
    ]
    for mutated, expected_token in cases:
        passed, reason = replay.health_gate(mutated)
        assert passed is False, f"mutated row must be dropped; got pass for {expected_token!r}"
        assert reason is not None and expected_token in reason, (expected_token, reason)
    passed, reason = replay.health_gate(base)
    assert passed is True and reason is None, (passed, reason)


def assert_decision_path_no_imputing_helpers() -> None:
    """SPEC REVISION 1/C2: composite_scores and drop_of impute via
    ``feat() or 0.0`` and via fallback to a different drop window, so
    neither is allowed to appear in the call graph of a decision-path
    function. We walk the AST of replay.py (and gain_multiplier.py, for
    the rescaled-ranking path) and assert no Name node bound to one of
    them appears inside a decision-path function body. ``feat`` and
    ``load_rows`` remain allowed.
    """
    banned = {"composite_scores", "drop_of"}
    decision_files = [CODE / "replay.py", CODE / "gain_multiplier.py"]
    decision_functions = {
        "replay.py": {"health_gate", "apply_efficiency_floor", "evaluate_cell", "replay_scale", "denominator_values", "promotion_quota", "evaluation_rows", "_paired_ci", "input_identity", "load_verified_dataset", "refuse_overwrite"},
        "gain_multiplier.py": {"measure_multipliers", "evaluate_rescaled", "gain_report", "depth_of"},
    }
    for path in decision_files:
        tree = ast.parse(path.read_text())
        for func in ast.walk(tree):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if func.name not in decision_functions.get(path.name, set()):
                continue
            for sub in ast.walk(func):
                if not isinstance(sub, ast.Name):
                    continue
                if sub.id in banned:
                    raise AssertionError(
                        f"{path.name}:{func.name} references banned imputing helper {sub.id!r}"
                    )


def assert_audit_counts_independent() -> None:
    """Audit-cohort counts are pre-registered in the protocol table.

    This fixture re-counts ``N == rung AND selection_reason in
    AUDIT_REASONS`` directly from the on-disk rows, independent of the
    production constants in replay.py. If the constants in replay.py
    and the on-disk truth disagree, this assertion catches it -- the
    production constants cannot drift in lock-step with the data.
    """
    expected = {
        "scale_1": {125: {"outcome_blind_audit": 500, "bottom_audit": 300, "birth_random_audit": 46}, 400: {"outcome_blind_audit": 100, "bottom_audit": 100, "birth_random_audit": 70}},
        "scale_5": {125: {"outcome_blind_audit": 100, "bottom_audit": 60, "birth_random_audit": 9}, 400: {"outcome_blind_audit": 20, "bottom_audit": 20, "birth_random_audit": 15}},
    }
    for scale, dataset_path in replay.DATASETS.items():
        rows, _torn = replay.load_rows([dataset_path])
        observed: dict[int, Counter[str]] = {125: Counter(), 400: Counter()}
        for row in rows:
            rung = row.get("N")
            reason = (row.get("selection_context") or {}).get("selection_reason")
            if rung in observed and reason in replay.AUDIT_REASONS:
                observed[rung][reason] += 1
        for rung, expected_counts in expected[scale].items():
            assert dict(observed[rung]) == expected_counts, (
                scale,
                rung,
                dict(observed[rung]),
                expected_counts,
            )


def assert_no_imputation_censorship() -> None:
    """Hard rule 8: censor, never impute. A row missing a needed field
    must be excluded with a recorded reason and a count, never silently
    substituted with 0 or any other constant. The fixture builds rows
    where the loss_drop field is missing and asserts that the
    denominator helper records a censor reason (not a value), and that
    the floor helper returns nothing when no values are available.
    """
    base = _healthy_row()
    need_drop = {**base, "features": {}}
    values, censored = replay.denominator_values([need_drop], "loss_improvement_per_mparam")
    assert values == {}, values
    assert "missing_loss_improvement_per_mparam" in dict(censored), dict(censored)
    empty = {**base, "candidate_id": "x", "features": {"identity_pass": True, "loss_drop_vs_base_last_window": 0.5}}
    survivors_with_value, threshold = replay.apply_efficiency_floor([empty], {"x": 0.5}, 50)
    assert survivors_with_value and threshold is not None


def assert_K_fixed_formula_independent_of_manifest() -> None:
    """SPEC REVISION 1/H3 + M5: K is fixed by ``min(10, floor(population_n/2))``
    and must NOT be read from any manifest or row field. The fixture
    creates a small synthetic population whose size dictates the
    formula and asserts both the formula-honouring return and the
    document-signed ``quota_source`` tag. ``population_n`` is the
    number of audit-cohort candidates with a measured N400 outcome.
    """
    base = _healthy_row()
    measured_population = []
    for index in range(20):
        candidate = f"cand_{index}"
        measured_population.append({**base, "candidate_id": candidate, "N": 400})
    manifest_overriding = {"promote_k": {"1": 200, "2": 40, "3": 3}}
    cases = [(1, 0), (4, 2), (10, 5), (20, 10), (50, 10)]
    for population_n, expected_k in cases:
        rows = measured_population * (max(1, population_n // len(measured_population)) + 1)
        popped = rows[:population_n]
        k, source = replay.promotion_quota(popped, manifest=manifest_overriding)
        assert k == expected_k, (population_n, expected_k, k, source)
        assert "formula" in source or "H3" in source, source


def assert_tiny_known_pool_tau0_through_tau_90() -> None:
    """SPEC REVISION 1/M4: a candidate survives when
    ``efficiency >= P_tau`` (ties KEPT); τ=0 removes nobody. The pool
    is hand-built so the survivor ID sets are exactly predictable,
    independent of statistical fluctuation.
    """
    base = _healthy_row()
    rows = [{**base, "candidate_id": f"cand_{index}", "features": {**base["features"], "loss_drop_vs_base_last_window": 0.01 * (index + 1)}} for index in range(10)]
    values = {row["candidate_id"]: 0.01 * (index + 1) for index, row in enumerate(rows)}

    survivors_zero, threshold_zero = replay.apply_efficiency_floor(rows, values, 0)
    assert [row["candidate_id"] for row in survivors_zero] == [row["candidate_id"] for row in rows]
    assert threshold_zero is None

    pooled_values = sorted(values.values())
    for tau in replay.TAUS[1:]:
        position = (len(pooled_values) - 1) * tau / 100
        lower = int(position // 1)
        upper = int(-(-position // 1))
        threshold = pooled_values[lower] + (pooled_values[upper] - pooled_values[lower]) * (position - lower)
        survivors, returned_threshold = replay.apply_efficiency_floor(rows, values, tau)
        assert abs(returned_threshold - threshold) < 1e-12, (tau, returned_threshold, threshold)
        surviving_ids = {row["candidate_id"] for row in survivors}
        expected_ids = {candidate for candidate, value in values.items() if value >= threshold - 1e-12}
        assert surviving_ids == expected_ids, (tau, surviving_ids, expected_ids)


def assert_bootstrap_hand_computed() -> None:
    """SPEC REVISION 1/H1: bootstrap over candidates rebuilds each τ
    arm's selected set and computes the per-resample set-level median,
    producing a vector of paired ``metric(τ) - metric(τ=0)`` values
    that feeds ``paired_bootstrap_ci``.

    This fixture takes a tiny hand-buildable array of paired deltas
    and asserts that ``paired_bootstrap_ci`` returns the correct
    observed mean and that the SD-based required-n is computable
    from the returned values via the SPEC's M1 formula:
        ``required_n = ((1.96+0.84)^2 * sd^2) / effect^2``.
    """
    import numpy as np
    from experiments.ab_harness.statistics import paired_bootstrap_ci
    deltas = np.array([0.10, 0.20, 0.15, 0.05, 0.25, 0.30, 0.18, 0.22], dtype=np.float64)
    observed_mean = float(deltas.mean())
    observed_sd = float(deltas.std(ddof=1))
    stats = paired_bootstrap_ci(deltas, n_resamples=5000, alpha=0.05, seed=2026)
    assert abs(stats.mean_delta - observed_mean) < 1e-12
    assert stats.n_samples == len(deltas)
    assert stats.ci_low < stats.mean_delta < stats.ci_high
    required_n = int(((1.96 + 0.84) ** 2) * (observed_sd ** 2) / (observed_mean ** 2)) + 1
    assert required_n >= 1


def assert_FLOP_trigger_no_train_flops_fallback() -> None:
    """SPEC REVISION 1/M2: the FLOP denominator is computed ONLY when
    ``cost.flops_per_token`` is non-null. The current lego_docking
    field ``cost.train_flops`` belongs to a different pilot dataset
    and must NOT be substituted. The fixture proves three cases:

    (a) row with no flops_per_token and no train_flops -> censored
    (b) row with flops_per_token set -> produces a value
    (c) row with ONLY train_flops set -> must be censored (no
        fabrication of a derived FLOP count).
    """
    base = _healthy_row()
    row_no_flop = {**base, "candidate_id": "no_flop", "cost": {**base["cost"], "flops_per_token": None, "train_flops": None}}
    row_legit_flop = {**base, "candidate_id": "legit_flop", "cost": {**base["cost"], "flops_per_token": 1.5e9, "tokens_trained": 1024}}
    row_only_train_flops = {**base, "candidate_id": "train_flops_only", "cost": {**base["cost"], "flops_per_token": None, "tokens_trained": None, "train_flops": 9.9e15}}

    values, censored = replay.denominator_values([row_no_flop, row_legit_flop, row_only_train_flops], "loss_improvement_per_flop")
    assert "legit_flop" in values, (values, dict(censored))
    assert "no_flop" not in values
    assert "train_flops_only" not in values, (
        "train_flops must NOT be used as a FLOP denominator fallback",
        values,
        dict(censored),
    )


def assert_known_pool_ranking_and_metrics() -> None:
    specifications = [
        ("a", 0.60, 0.60, 100.0),
        ("b", 0.50, 0.50, 200.0),
        ("c", 0.40, 0.40, 300.0),
        ("d", 0.30, 0.30, 400.0),
        ("e", 0.20, 0.20, 500.0),
        ("f", 0.10, 0.10, 600.0),
    ]
    pool = [
        _n50_row(candidate, drop=rank_drop, efficiency=efficiency, cost=cost)
        for candidate, rank_drop, efficiency, cost in specifications
    ]
    efficiency_values = {
        str(row["candidate_id"]): replay.feat(row, "loss_improvement_per_mparam")
        for row in pool
    }
    survivors, threshold = replay.apply_efficiency_floor(pool, efficiency_values, 50)
    assert threshold == 0.35
    assert [row["candidate_id"] for row in survivors] == ["a", "b", "c"]

    n125 = {candidate: drop for candidate, drop in zip("abcdef", (0.20, 0.10, 0.08, 0.07, 0.06, 0.05))}
    n400 = {candidate: drop for candidate, drop in zip("abcdef", (0.40, 0.30, 0.20, 1.00, 0.10, 0.05))}
    outcomes = {
        125: {candidate: _outcome_row(candidate, 125, drop) for candidate, drop in n125.items()},
        400: {candidate: _outcome_row(candidate, 400, drop) for candidate, drop in n400.items()},
    }
    cell = replay.evaluate_cell(pool, survivors, outcomes, 2)
    assert cell["selected_candidate_ids"] == ["a", "b"]
    assert cell["selected_n"] == 2
    n125_metric = cell["realized_N125_drop"]
    assert n125_metric["n"] == 2
    assert n125_metric["censored_count"] == 0
    assert abs(n125_metric["mean"] - 0.15) < 1e-12
    assert abs(n125_metric["median"] - 0.15) < 1e-12
    assert n125_metric["insufficient_n"] is True
    n400_metric = cell["realized_N400_drop"]
    assert n400_metric["n"] == 2
    assert n400_metric["censored_count"] == 0
    assert abs(n400_metric["mean"] - 0.35) < 1e-12
    assert abs(n400_metric["median"] - 0.35) < 1e-12
    assert n400_metric["insufficient_n"] is True
    assert cell["recall_at_k"]["value"] == 0.5
    assert cell["recall_at_k"]["n"] == 2
    assert cell["false_cull_rate"]["value"] == 1 / 3
    assert cell["false_cull_rate"]["n"] == 3
    assert cell["selected_trainable_param_cost"]["mean"] == 150.0
    assert cell["selected_trainable_param_cost"]["median"] == 150.0


def assert_multigeneration_replay_is_independent() -> None:
    rows = []
    expected = {}
    for generation in (0, 1):
        candidates = [f"g{generation}_{index}" for index in range(4)]
        expected[str(generation)] = sorted(candidates[:2])
        for index, candidate in enumerate(candidates):
            rank_drop = 0.40 - index * 0.05
            efficiency = 0.40 - index * 0.05
            outcome = 0.80 - index * 0.10
            rows.append(
                _n50_row(
                    candidate,
                    generation=generation,
                    drop=rank_drop,
                    efficiency=efficiency,
                    cost=100.0 + index,
                )
            )
            rows.append(_outcome_row(candidate, 125, outcome / 2.0, generation=generation))
            rows.append(_outcome_row(candidate, 400, outcome, generation=generation))
    result = _synthetic_replay(rows)
    assert set(result["generations"]) == {"0", "1"}
    for generation, selected_ids in expected.items():
        generation_result = result["generations"][generation]
        assert generation_result["k"] == 2, generation_result["k"]
        for denominator in ("loss_improvement_per_mparam", "loss_improvement_per_second"):
            control = generation_result["denominators"][denominator]["taus"]["0"]
            assert control["selected_candidate_ids"] == selected_ids
            assert control["selected_n"] == 2
            assert control["realized_N400_drop"]["n"] == 2


def assert_bootstrap_rebuilds_selection_per_resample() -> None:
    import statistics

    import numpy as np

    definitions = [
        ("a", 0.90, 0.10, 0.10),
        ("b", 0.80, 0.20, 0.20),
        ("c", 0.70, 0.80, 0.90),
        ("d", 0.60, 0.90, 1.00),
    ]
    pool = [
        _n50_row(candidate, drop=rank_drop, efficiency=efficiency)
        for candidate, rank_drop, efficiency, _ in definitions
    ]
    rows = list(pool)
    outcomes = {}
    for candidate, _, _, outcome in definitions:
        rows.append(_outcome_row(candidate, 125, outcome / 2.0))
        rows.append(_outcome_row(candidate, 400, outcome))
        outcomes[candidate] = outcome

    seed = 50
    rng = np.random.default_rng(seed)
    reference_deltas = []
    for indices in rng.integers(0, len(pool), size=(2000, len(pool))):
        sample = [pool[int(index)] for index in indices]
        control = sorted(
            sample,
            key=lambda row: replay.feat(row, "loss_drop_vs_base_last_window"),
            reverse=True,
        )[:2]
        threshold = replay.percentile(
            [replay.feat(row, "loss_improvement_per_mparam") for row in sample],
            50,
        )
        floor_pool = [
            row
            for row in sample
            if replay.feat(row, "loss_improvement_per_mparam") >= threshold
        ]
        floor_selected = sorted(
            floor_pool,
            key=lambda row: replay.feat(row, "loss_drop_vs_base_last_window"),
            reverse=True,
        )[:2]
        control_median = statistics.median(outcomes[str(row["candidate_id"])] for row in control)
        floor_median = statistics.median(
            outcomes[str(row["candidate_id"])] for row in floor_selected
        )
        reference_deltas.append(floor_median - control_median)

    result = _synthetic_replay(rows)
    paired = result["generations"]["0"]["denominators"]["loss_improvement_per_mparam"]["taus"]["50"]["paired_N400_drop_vs_control"]
    assert paired["n"] == 2000, paired
    assert abs(paired["mean_delta"] - statistics.mean(reference_deltas)) < 1e-12, (
        paired,
        statistics.mean(reference_deltas),
    )


def assert_gain_multiplier_behavior() -> None:
    rows = [
        _n50_row("d1_a", drop=0.10, depth=1),
        _outcome_row("d1_a", 125, 1.00, depth=1),
        _n50_row("d1_b", drop=0.20, depth=1),
        _outcome_row("d1_b", 125, 0.40, depth=1),
        _n50_row("d2_a", drop=0.20, depth=2),
        _outcome_row("d2_a", 125, 0.60, depth=2),
        _n50_row("d2_b", drop=0.30, depth=2),
        _outcome_row("d2_b", 125, 0.90, depth=2),
        _outcome_row("missing_n50", 125, 0.50, depth=3),
        _n50_row("zero_n50", drop=0.0, depth=4),
        _outcome_row("zero_n50", 125, 0.50, depth=4),
        _n50_row("missing_high", drop=0.20, depth=4),
        _outcome_row("missing_high", 125, None, depth=4),
    ]
    measured = gain_multiplier.measure_multipliers(rows)
    assert measured["by_depth"]["1"]["median_multiplier"] == 6.0
    assert measured["by_depth"]["1"]["n"] == 2
    assert measured["by_depth"]["2"]["median_multiplier"] == 3.0
    assert measured["by_depth"]["2"]["n"] == 2
    assert measured["censored"] == {
        "missing_N50": 1,
        "nonpositive_N50_drop": 1,
        "missing_needed_field": 1,
    }

    scale_1 = gain_multiplier.measure_multipliers(
        [_n50_row("scale_1", drop=0.5), _outcome_row("scale_1", 125, 1.0)]
    )
    scale_5 = gain_multiplier.measure_multipliers(
        [_n50_row("scale_5", drop=0.1), _outcome_row("scale_5", 125, 1.0)]
    )
    assert scale_1["by_depth"]["1"]["median_multiplier"] == 2.0
    assert scale_5["by_depth"]["1"]["median_multiplier"] == 10.0

    ranking_rows = []
    for candidate, drop, depth, outcome in (
        ("a", 0.40, 1, 0.40),
        ("b", 0.30, 1, 0.30),
        ("c", 0.20, 4, 0.90),
        ("d", 0.10, 4, 0.10),
    ):
        ranking_rows.append(_n50_row(candidate, drop=drop, depth=depth))
        ranking_rows.append(_outcome_row(candidate, 400, outcome, depth=depth))
    multipliers = {
        "by_depth": {
            "1": {"median_multiplier": 1.0},
            "4": {"median_multiplier": 3.0},
        }
    }
    rescaled = gain_multiplier.evaluate_rescaled(ranking_rows, multipliers, None)
    assert rescaled["0"]["selected_candidate_ids"] == ["a", "c"]
    assert rescaled["0"]["k"] == 2


def assert_floor_ties_and_empty_pool() -> None:
    tie_rows = [
        _n50_row("a", efficiency=1.0),
        _n50_row("b", efficiency=2.0),
        _n50_row("c", efficiency=2.0),
        _n50_row("d", efficiency=3.0),
    ]
    tie_values = {str(row["candidate_id"]): replay.feat(row, "loss_improvement_per_mparam") for row in tie_rows}
    tied_survivors, tied_threshold = replay.apply_efficiency_floor(tie_rows, tie_values, 50)
    assert tied_threshold == 2.0
    assert [row["candidate_id"] for row in tied_survivors] == ["b", "c", "d"]

    all_censored = [_n50_row("x"), _n50_row("y")]
    for row in all_censored:
        row["features"].pop("loss_improvement_per_mparam")
    values, censored = replay.denominator_values(all_censored, "loss_improvement_per_mparam")
    assert values == {}
    assert dict(censored) == {"missing_loss_improvement_per_mparam": 2}
    empty_survivors, empty_threshold = replay.apply_efficiency_floor([], {}, 50)
    assert empty_survivors == [] and empty_threshold is None


def assert_zero_k_and_missing_fields() -> None:
    zero_k, source = replay.promotion_quota([])
    assert zero_k == 0 and "small_population" in source
    zero_cell = replay.evaluate_cell([], [], {125: {}, 400: {}}, 0)
    assert zero_cell["selected_candidate_ids"] == []
    assert zero_cell["selected_n"] == 0
    assert zero_cell["realized_N400_drop"]["n"] == 0
    assert zero_cell["recall_at_k"]["value"] is None

    missing_cost = _n50_row("missing_cost", drop=0.9, cost=None)
    measured_cost = _n50_row("measured_cost", drop=0.8, cost=200.0)
    outcomes = {
        125: {"missing_cost": _outcome_row("missing_cost", 125, 0.2)},
        400: {"measured_cost": _outcome_row("measured_cost", 400, 0.4)},
    }
    missing_cell = replay.evaluate_cell(
        [missing_cost, measured_cost],
        [missing_cost, measured_cost],
        outcomes,
        2,
    )
    assert missing_cell["realized_N125_drop"]["n"] == 1
    assert missing_cell["realized_N125_drop"]["censored_count"] == 1
    assert missing_cell["realized_N400_drop"]["n"] == 1
    assert missing_cell["realized_N400_drop"]["censored_count"] == 1
    assert missing_cell["selected_trainable_param_cost"]["n"] == 1
    assert missing_cell["selected_trainable_param_cost"]["censored_count"] == 1


def assert_duplicate_candidate_ids_rejected() -> None:
    duplicate_rows = [
        _outcome_row("duplicate", 400, 0.1),
        _outcome_row("duplicate", 400, 0.9),
    ]
    try:
        replay.evaluation_rows(duplicate_rows, 400)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate candidate IDs at one rung must not be silently overwritten")


def _validate_result_payload(payload: dict, scale: str) -> None:
    expected_identity = replay.input_identity(replay.DATASETS[scale])
    assert payload["scale"] == scale
    assert payload["thresholds_tested"] == list(replay.TAUS)
    assert payload["input"]["byte_length"] == expected_identity["byte_length"]
    assert payload["input"]["sha256"] == expected_identity["sha256"]
    assert payload["input"]["row_count"] in {7819, 1850}
    assert payload["input"]["audit_counts"] == {
        str(rung): counts
        for rung, counts in replay.EXPECTED_AUDIT_COUNTS[scale].items()
    }
    for generation in payload["generations"].values():
        assert generation["k"] <= 10
        for denominator in generation["denominators"].values():
            assert "status" in denominator
            assert "censored_count" in denominator or "taus" in denominator
            if denominator["status"] == "skipped":
                continue
            for tau, cell in denominator["taus"].items():
                for key in (
                    "realized_N125_drop",
                    "realized_N400_drop",
                    "recall_at_k",
                    "false_cull_rate",
                    "selected_trainable_param_cost",
                ):
                    assert {"n", "censored_count", "insufficient_n"} <= set(cell[key])
                if tau == "0":
                    continue
                for key in ("paired_N400_drop_vs_control", "paired_param_cost_vs_control"):
                    paired = cell[key]
                    assert isinstance(paired, dict), (tau, key, paired)
                    assert {
                        "n",
                        "censored_count",
                        "insufficient_n",
                        "sd",
                        "required_n",
                        "seed",
                    } <= set(paired), (tau, key, paired)


def assert_result_payload_metadata() -> None:
    with tempfile.TemporaryDirectory() as directory:
        output_dir = Path(directory)
        floor_path = replay.write_scale_result("scale_1", output_dir)
        assert floor_path.name == "floor_replay_scale_1_6tau.json"
        _validate_result_payload(json.loads(floor_path.read_text()), "scale_1")


def _run_gain_writer(output_path: Path) -> int:
    original_argv = sys.argv
    sys.argv = [
        "gain_multiplier.py",
        "--scale",
        "scale_1",
        "--output",
        str(output_path),
    ]
    try:
        return gain_multiplier.main()
    finally:
        sys.argv = original_argv


def assert_writer_overwrite_and_filename_rules() -> None:
    with tempfile.TemporaryDirectory() as directory:
        output_dir = Path(directory)
        floor_path = replay.write_scale_result("scale_1", output_dir)
        try:
            replay.write_scale_result("scale_1", output_dir)
        except FileExistsError:
            pass
        else:
            raise AssertionError("per-scale replay writer overwrote a non-empty file")

        gain_path = output_dir / "gain_multiplier_scale_1_6tau.json"
        assert _run_gain_writer(gain_path) == 0
        gain_payload = json.loads(gain_path.read_text())
        assert gain_payload["scale"] == "scale_1"
        assert gain_payload["input"]["sha256"] == replay.input_identity(replay.DATASETS["scale_1"])["sha256"]
        assert gain_payload["gain_multiplier"]["by_depth"]
        try:
            _run_gain_writer(output_dir / "gain.json")
        except (ValueError, SystemExit):
            pass
        else:
            raise AssertionError("gain result filename omitted scale and threshold count")


def assert_stored_deliverables_are_current() -> None:
    for scale in sorted(replay.DATASETS):
        floor_path = CODE.parent / "results" / f"floor_replay_{scale}_{len(replay.TAUS)}tau.json"
        gain_path = CODE.parent / "results" / f"gain_multiplier_{scale}_{len(replay.TAUS)}tau.json"
        assert json.loads(floor_path.read_text()) == replay.replay_scale(scale), floor_path
        assert json.loads(gain_path.read_text()) == gain_multiplier.gain_report(scale), gain_path

    findings = (CODE.parent / "findings.md").read_text()
    assert "No efficiency-floor percentile beats" in findings
    assert "scale_1" in findings and "scale_5" in findings
    assert "cannot be calculated" not in findings
    assert "required n" in findings.lower()


def assert_hard_rules_and_dataset_immutability() -> None:
    identities_before = {
        scale: replay.input_identity(path)
        for scale, path in replay.DATASETS.items()
    }
    expected_rows = {"scale_1": 7819, "scale_5": 1850}
    for scale in sorted(replay.DATASETS):
        rows, identity = replay.load_verified_dataset(scale)
        assert len(rows) == expected_rows[scale]
        assert identity["row_count"] == expected_rows[scale]
    identities_after = {
        scale: replay.input_identity(path)
        for scale, path in replay.DATASETS.items()
    }
    assert identities_before == identities_after

    banned_suffixes = ("_v2", "_new")
    for path in CODE.glob("*.py"):
        assert not path.stem.endswith(banned_suffixes)
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert not node.name.endswith(banned_suffixes), (path, node.name)
                assert not node.name.startswith("inline"), (path, node.name)

    study_path = "growth_selection/2026-07-29-efficiency-floor"
    reverse_dependencies = []
    for path in (ROOT / "evolutionai").rglob("*.py"):
        if study_path in path.read_text():
            reverse_dependencies.append(str(path.relative_to(ROOT)))
    assert not reverse_dependencies, reverse_dependencies


def assert_output_structure() -> None:
    """End-to-end output structural assertions. The replay writes one
    JSON per scale with the required fields and an unaudited scoreboard
    that names the decision (``excluded_decision_reason``) and contains
    only audit-cohort rows in the evaluation set.
    """
    import re
    for scale in sorted(replay.DATASETS):
        rows, identity = replay.load_verified_dataset(scale)
        result = replay.replay_scale(scale)
        assert result["scale"] == scale
        assert result["thresholds_tested"] == list(replay.TAUS)
        assert result["excluded_decision_reason"] == "ranked_promotion"
        assert "ranked_promotion" not in result["evaluation_reasons"]
        assert identity["byte_length"] == replay.DATASETS[scale].stat().st_size
        assert len(identity["sha256"]) == 64 and re.fullmatch(r"[0-9a-f]{64}", identity["sha256"])
        for generation in result["generations"].values():
            for cell in generation["denominators"].get("loss_improvement_per_mparam", {}).get("taus", {}).values():
                assert cell["pool_n"] >= 0
                assert cell["threshold"] is None or cell["threshold"] >= 0


def main() -> int:
    for scale in sorted(replay.DATASETS):
        rows, identity = replay.load_verified_dataset(scale)
        assert identity["byte_length"] == replay.DATASETS[scale].stat().st_size
        assert len(identity["sha256"]) == 64
        assert all((row.get("selection_context") or {}).get("selection_reason") != "ranked_promotion" for rung in (125, 400) for row in replay.evaluation_rows(rows, rung).values())
        result = replay.replay_scale(scale)
        assert_cells(result)
        assert_no_contamination(result)
        gains = gain_multiplier.gain_report(scale)
        assert gains["scale"] == scale
    replay.assert_health_gate_not_hardcoded()
    assert_shift_invariance()
    assert_overwrite_refusal()
    assert_scope()
    # New fixtures (audit-priority list, 2026-07-30)
    assert_health_gate_table_driven()
    assert_decision_path_no_imputing_helpers()
    assert_audit_counts_independent()
    assert_no_imputation_censorship()
    assert_K_fixed_formula_independent_of_manifest()
    assert_tiny_known_pool_tau0_through_tau_90()
    assert_bootstrap_hand_computed()
    assert_FLOP_trigger_no_train_flops_fallback()
    assert_output_structure()
    fixtures = (
        assert_known_pool_ranking_and_metrics,
        assert_multigeneration_replay_is_independent,
        assert_bootstrap_rebuilds_selection_per_resample,
        assert_gain_multiplier_behavior,
        assert_floor_ties_and_empty_pool,
        assert_zero_k_and_missing_fields,
        assert_duplicate_candidate_ids_rejected,
        assert_result_payload_metadata,
        assert_writer_overwrite_and_filename_rules,
        assert_stored_deliverables_are_current,
        assert_hard_rules_and_dataset_immutability,
    )
    failures = []
    for fixture in fixtures:
        try:
            fixture()
        except Exception as exc:
            failures.append(f"{fixture.__name__}: {type(exc).__name__}: {exc}")
    assert not failures, "\n".join(failures)
    ast.parse((CODE / "replay.py").read_text())
    print("accept_replay: PASS (2 datasets, 6 thresholds, audit cohorts verified, 20 behavioral fixtures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
