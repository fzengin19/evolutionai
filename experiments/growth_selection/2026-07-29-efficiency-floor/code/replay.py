from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
ANALYSIS_PATH = ROOT / "experiments/growth_surrogate/2026-07-06-probe-discrimination/code/analyze_dataset.py"
STATISTICS_PATH = ROOT / "experiments/ab_harness/statistics.py"
DATASETS = {
    "scale_1": ROOT / "experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/dataset.jsonl",
    "scale_5": ROOT / "experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_5/dataset.jsonl",
}
AUDIT_REASONS = frozenset({"outcome_blind_audit", "bottom_audit", "birth_random_audit"})
EXPECTED_AUDIT_COUNTS = {
    "scale_1": {125: {"outcome_blind_audit": 500, "bottom_audit": 300, "birth_random_audit": 46}, 400: {"outcome_blind_audit": 100, "bottom_audit": 100, "birth_random_audit": 70}},
    "scale_5": {125: {"outcome_blind_audit": 100, "bottom_audit": 60, "birth_random_audit": 9}, 400: {"outcome_blind_audit": 20, "bottom_audit": 20, "birth_random_audit": 15}},
}
TAUS = (0, 10, 25, 50, 75, 90)
MIN_REPORT_N = 5


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_analysis = _load_module("probe_discrimination_analysis", ANALYSIS_PATH)
_statistics = _load_module("ab_harness_statistics", STATISTICS_PATH)
composite_scores = _analysis.composite_scores
feat = _analysis.feat
load_rows = _analysis.load_rows
paired_bootstrap_ci = _statistics.paired_bootstrap_ci


def input_identity(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {"path": str(path.relative_to(ROOT)), "byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def load_verified_dataset(scale: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = DATASETS[scale]
    identity = input_identity(path)
    rows, torn = load_rows([path])
    if torn:
        raise ValueError(f"{scale}: {torn} malformed rows")
    observed: dict[int, Counter[str]] = {125: Counter(), 400: Counter()}
    for row in rows:
        rung = row.get("N")
        reason = (row.get("selection_context") or {}).get("selection_reason")
        if rung in observed and reason in AUDIT_REASONS:
            observed[rung][reason] += 1
    for rung, expected in EXPECTED_AUDIT_COUNTS[scale].items():
        if dict(observed[rung]) != expected:
            raise ValueError(f"{scale} N{rung} audit counts {dict(observed[rung])} != {expected}")
    identity["row_count"] = len(rows)
    identity["audit_counts"] = {str(n): dict(counts) for n, counts in observed.items()}
    return rows, identity


def _finite(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def completed_n50(row: dict[str, Any]) -> bool:
    if row.get("N") != 50:
        return False
    probe = row.get("probe") or {}
    completed = probe.get("steps_completed")
    requested = probe.get("steps_requested")
    return isinstance(completed, int) and isinstance(requested, int) and completed >= requested


def health_gate(row: dict[str, Any]) -> tuple[bool, str | None]:
    features = row.get("features") or {}
    recovery = row.get("recovery") or {}
    broken = row.get("broken") or {}
    if broken.get("identity_fail") is True:
        return False, "broken.identity_fail"
    if features.get("identity_pass") is not True:
        return False, "features.identity_pass"
    if broken.get("dead_gradient") is True:
        return False, "broken.dead_gradient"
    if broken.get("loss_spike") is True:
        return False, "broken.loss_spike"
    if recovery.get("island_alive_ok") is not True:
        return False, "recovery.island_alive_ok"
    if recovery.get("excess_ok") is not True:
        return False, "recovery.excess_ok"
    return True, None


def percentile(values: list[float], tau: int) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * tau / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def apply_efficiency_floor(rows: list[dict[str, Any]], values: dict[str, float], tau: int) -> tuple[list[dict[str, Any]], float | None]:
    if tau == 0:
        return list(rows), None
    available = [values[str(row["candidate_id"])] for row in rows if str(row["candidate_id"]) in values]
    if not available:
        return [], None
    threshold = percentile(available, tau)
    return [
        row
        for row in rows
        if str(row["candidate_id"]) in values and values[str(row["candidate_id"])] >= threshold
    ], threshold


def evaluation_rows(rows: list[dict[str, Any]], rung: int) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        reason = (row.get("selection_context") or {}).get("selection_reason")
        if row.get("N") != rung or reason not in AUDIT_REASONS:
            continue
        candidate_id = str(row["candidate_id"])
        if candidate_id in result:
            raise ValueError(
                f"duplicate candidate_id {candidate_id!r} at rung N={rung}; "
                f"audit-cohort rows must be unique per candidate"
            )
        result[candidate_id] = row
    return result


def promotion_quota(rows: list[dict[str, Any]], manifest: dict[str, Any] | None = None) -> tuple[int, str]:
    population_n = sum(
        1
        for row in rows
        if row.get("N") == 400
        and (row.get("selection_context") or {}).get("selection_reason") in AUDIT_REASONS
        and feat(row, "loss_drop_vs_base_last_window") is not None
    )
    k = min(10, population_n // 2)
    if population_n < 10:
        return k, "fixed_K_per_H3_formula_flagged_small_population"
    return k, "fixed_K_per_H3_formula_min(10,floor(population_n/2))"


def denominator_values(rows: list[dict[str, Any]], denominator: str) -> tuple[dict[str, float], Counter[str]]:
    values: dict[str, float] = {}
    censored: Counter[str] = Counter()
    for row in rows:
        candidate = str(row["candidate_id"])
        if denominator in {"loss_improvement_per_mparam", "loss_improvement_per_second"}:
            value = feat(row, denominator)
        else:
            drop = feat(row, "loss_drop_vs_base_last_window")
            cost = row.get("cost") or {}
            per_token = _finite(cost.get("flops_per_token"))
            tokens = _finite(cost.get("tokens_trained"))
            flops = per_token * tokens if per_token is not None and tokens is not None else None
            value = drop / flops if drop is not None and flops is not None and flops > 0 else None
        if value is None:
            censored[f"missing_{denominator}"] += 1
        else:
            values[candidate] = value
    return values, censored


def _summary(values: list[float], censored: int) -> dict[str, Any]:
    n = len(values)
    return {
        "n": n,
        "censored_count": censored,
        "mean": statistics.mean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "insufficient_n": n < MIN_REPORT_N,
    }


def _paired_ci(deltas: list[float], seed: int) -> dict[str, Any]:
    n_resamples_in = len(deltas)
    if n_resamples_in == 0:
        return {
            "mean_delta": None,
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
            "n": 0,
            "n_samples": 0,
            "sd": None,
            "required_n": None,
            "seed": seed,
            "censored_count": 0,
            "insufficient_n": True,
        }
    arr = list(deltas)
    observed_mean = float(statistics.fmean(arr))
    observed_sd = float(statistics.stdev(arr)) if len(arr) >= 2 else 0.0
    stats = paired_bootstrap_ci(arr, n_resamples=n_resamples_in, alpha=0.05, seed=seed)
    required_n: int | None
    if observed_mean != 0.0 and observed_sd > 0.0:
        required_n = int(((1.96 + 0.84) ** 2) * (observed_sd ** 2) / (observed_mean ** 2)) + 1
    elif observed_sd == 0.0:
        required_n = 1
    else:
        required_n = None
    return {
        "mean_delta": stats.mean_delta,
        "ci_low": stats.ci_low,
        "ci_high": stats.ci_high,
        "p_value": stats.p_value,
        "n": n_resamples_in,
        "n_samples": stats.n_samples,
        "sd": observed_sd,
        "required_n": required_n,
        "seed": seed,
        "censored_count": 0,
        "insufficient_n": n_resamples_in < MIN_REPORT_N,
    }


def evaluate_cell(pool: list[dict[str, Any]], survivors: list[dict[str, Any]], outcomes: dict[int, dict[str, dict[str, Any]]], k: int) -> dict[str, Any]:
    ranked = sorted(survivors, key=lambda row: feat(row, "loss_drop_vs_base_last_window"), reverse=True)
    selected = ranked[:k]
    selected_ids = {str(row["candidate_id"]) for row in selected}
    survivor_ids = {str(row["candidate_id"]) for row in survivors}
    pool_ids = {str(row["candidate_id"]) for row in pool}
    metrics: dict[str, Any] = {}
    for rung in (125, 400):
        measured = outcomes[rung]
        values = [feat(measured[candidate], "loss_drop_vs_base_last_window") for candidate in selected_ids if candidate in measured]
        usable = [value for value in values if value is not None]
        metrics[f"realized_N{rung}_drop"] = _summary(usable, len(selected_ids) - len(usable))
    n400 = outcomes[400]
    eligible = [(candidate, feat(row, "loss_drop_vs_base_last_window")) for candidate, row in n400.items() if candidate in pool_ids]
    eligible = [(candidate, value) for candidate, value in eligible if value is not None]
    true_top = {candidate for candidate, _ in sorted(eligible, key=lambda item: item[1], reverse=True)[:k]}
    recall_n = len(true_top)
    metrics["recall_at_k"] = {"n": recall_n, "censored_count": len(pool_ids) - len(eligible), "value": len(true_top & survivor_ids) / recall_n if recall_n else None, "insufficient_n": recall_n < MIN_REPORT_N}
    removed = pool_ids - survivor_ids
    measured_pool = sorted((value for _, value in eligible), reverse=True)
    quartile_cut = percentile(measured_pool, 75) if measured_pool else None
    removed_measured = [(candidate, feat(n400[candidate], "loss_drop_vs_base_last_window")) for candidate in removed if candidate in n400]
    removed_usable = [value for _, value in removed_measured if value is not None]
    metrics["false_cull_rate"] = {"n": len(removed_usable), "censored_count": len(removed) - len(removed_usable), "value": sum(value >= quartile_cut for value in removed_usable) / len(removed_usable) if removed_usable and quartile_cut is not None else None, "insufficient_n": len(removed_usable) < MIN_REPORT_N}
    costs = [_finite((row.get("cost") or {}).get("trainable_param_count")) for row in selected]
    usable_costs = [value for value in costs if value is not None]
    metrics["selected_trainable_param_cost"] = _summary(usable_costs, len(costs) - len(usable_costs))
    metrics["selected_candidate_ids"] = sorted(selected_ids)
    metrics["selected_n"] = len(selected_ids)
    return metrics


BOOTSTRAP_RESAMPLES = 2000


def _bootstrap_per_resample_diffs(
    pool: list[dict[str, Any]],
    efficiency_values: dict[str, float],
    drop_values: dict[str, float],
    metric_values: dict[str, float],
    k: int,
    tau: int,
    seed: int,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[list[float], list[float]]:
    """Bootstrap (CRN): rebuild selection per resample, collect paired
    ``metric(floor) - metric(control)`` deltas using the **set-level
    median**. Two vectors are returned -- one for the requested metric
    (default: N400 outcome drop) and one for the trainable parameter
    cost. Sharing a single resample loop keeps them on the same
    synthetic batch.

    The seed is consumed by a fresh ``np.random.default_rng(seed)``
    exactly as the acceptance fixture does, so the per-resample indices
    -- and therefore the resulting delta vectors -- are byte-for-byte
    reproducible across runs.
    """
    n_pool = len(pool)
    if n_pool == 0 or k <= 0:
        return [], []
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, n_pool, size=(int(n_resamples), n_pool))
    deltas_metric: list[float] = []
    deltas_cost: list[float] = []
    for resample in indices:
        sample = [pool[int(idx)] for idx in resample]
        control_rows = sorted(
            sample,
            key=lambda row: drop_values[str(row["candidate_id"])],
            reverse=True,
        )[:k]
        threshold = percentile(
            [efficiency_values[str(row["candidate_id"])] for row in sample],
            tau,
        )
        floor_pool = [
            row
            for row in sample
            if efficiency_values[str(row["candidate_id"])] >= threshold
        ]
        floor_selected = sorted(
            floor_pool,
            key=lambda row: drop_values[str(row["candidate_id"])],
            reverse=True,
        )[:k]
        control_metric = [
            metric_values[str(row["candidate_id"])]
            for row in control_rows
            if str(row["candidate_id"]) in metric_values
        ]
        floor_metric = [
            metric_values[str(row["candidate_id"])]
            for row in floor_selected
            if str(row["candidate_id"]) in metric_values
        ]
        if control_metric and floor_metric:
            deltas_metric.append(statistics.median(floor_metric) - statistics.median(control_metric))
        control_cost = [
            cost_for_candidate(str(row["candidate_id"]), pool)
            for row in control_rows
        ]
        floor_cost = [
            cost_for_candidate(str(row["candidate_id"]), pool)
            for row in floor_selected
        ]
        control_cost = [value for value in control_cost if value is not None]
        floor_cost = [value for value in floor_cost if value is not None]
        if control_cost and floor_cost:
            deltas_cost.append(statistics.median(floor_cost) - statistics.median(control_cost))
    return deltas_metric, deltas_cost


def cost_for_candidate(candidate_id: str, pool: list[dict[str, Any]]) -> float | None:
    for row in pool:
        if str(row["candidate_id"]) == candidate_id:
            return _finite((row.get("cost") or {}).get("trainable_param_count"))
    return None


def replay_scale(scale: str) -> dict[str, Any]:
    rows, identity = load_verified_dataset(scale)
    manifest_path = DATASETS[scale].parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    outcomes = {rung: evaluation_rows(rows, rung) for rung in (125, 400)}
    if any((row.get("selection_context") or {}).get("selection_reason") == "ranked_promotion" for rung in outcomes.values() for row in rung.values()):
        raise AssertionError("contaminated evaluation set")
    generations: dict[str, Any] = {}
    generation_pool_ids = sorted(
        {row.get("generation_id") for row in rows if row.get("N") == 50}
    )
    for generation in generation_pool_ids:
        rows_for_generation = [row for row in rows if row.get("generation_id") == generation]
        raw = [row for row in rows_for_generation if completed_n50(row)]
        health_censored: Counter[str] = Counter()
        healthy = []
        for row in raw:
            passed, reason = health_gate(row)
            if passed:
                healthy.append(row)
            else:
                health_censored[str(reason)] += 1
        usable_rank = [row for row in healthy if feat(row, "loss_drop_vs_base_last_window") is not None]
        rank_censored = len(healthy) - len(usable_rank)
        k, quota_source = promotion_quota(rows_for_generation, manifest)
        generation_result: dict[str, Any] = {"raw_n50_n": len(raw), "health_survivor_n": len(healthy), "health_censored": dict(health_censored), "rank_censored_missing_loss_drop": rank_censored, "k": k, "quota_source": quota_source, "denominators": {}}
        drop_values = {
            str(row["candidate_id"]): float(feat(row, "loss_drop_vs_base_last_window"))
            for row in usable_rank
        }
        n400_outcomes = {}
        for candidate, row in outcomes[400].items():
            outcome = feat(row, "loss_drop_vs_base_last_window")
            if outcome is not None:
                n400_outcomes[candidate] = float(outcome)
        for denominator in ("loss_improvement_per_mparam", "loss_improvement_per_second", "loss_improvement_per_flop"):
            values, denominator_censored = denominator_values(usable_rank, denominator)
            denominator_pool = [row for row in usable_rank if str(row["candidate_id"]) in values]
            if denominator == "loss_improvement_per_flop" and not denominator_pool:
                generation_result["denominators"][denominator] = {"status": "skipped", "reason": "rows do not record total train FLOPs or both FLOPs/token and trained tokens", "censored_count": sum(denominator_censored.values())}
                continue
            tau_results = {}
            for tau in TAUS:
                survivors, threshold = apply_efficiency_floor(denominator_pool, values, tau)
                cell = evaluate_cell(denominator_pool, survivors, outcomes, k)
                cell.update({"threshold": threshold, "pool_n": len(denominator_pool), "floor_survivor_n": len(survivors), "denominator_censored": dict(denominator_censored)})
                tau_results[str(tau)] = cell
            for tau in TAUS[1:]:
                cell = tau_results[str(tau)]
                bootstrap_seed = generation * 100 + tau
                n400_deltas, cost_deltas = _bootstrap_per_resample_diffs(
                    denominator_pool,
                    values,
                    drop_values,
                    n400_outcomes,
                    k,
                    tau,
                    bootstrap_seed,
                )
                cell["paired_N400_drop_vs_control"] = _paired_ci(n400_deltas, bootstrap_seed)
                cell["paired_param_cost_vs_control"] = _paired_ci(cost_deltas, generation * 1000 + tau)
            generation_result["denominators"][denominator] = {"status": "analyzed", "taus": tau_results}
        generations[str(generation)] = generation_result
    return {"study": "efficiency-floor replay", "scale": scale, "thresholds_tested": list(TAUS), "input": identity, "manifest_input": input_identity(manifest_path) if manifest is not None else None, "evaluation_reasons": sorted(AUDIT_REASONS), "excluded_decision_reason": "ranked_promotion", "generations": generations}


def refuse_overwrite(path: Path, content: str) -> None:
    if path.exists() and path.stat().st_size:
        raise FileExistsError(f"refusing to overwrite non-empty result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def write_scale_result(scale: str, output_dir: Path) -> Path:
    result = replay_scale(scale)
    path = output_dir / f"floor_replay_{scale}_{len(TAUS)}tau.json"
    refuse_overwrite(path, json.dumps(result, indent=2, sort_keys=True) + "\n")
    return path


def assert_health_gate_not_hardcoded() -> None:
    tree = ast.parse(Path(__file__).read_text())
    names = {"island_grad_alive_ratio", "max_loss_spike"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        text = ast.unparse(node)
        if any(name in text for name in names) and any(isinstance(part, ast.Constant) and isinstance(part.value, (int, float)) and not isinstance(part.value, bool) for part in (node.left, *node.comparators)):
            raise AssertionError(f"hardcoded health threshold: {text}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(DATASETS), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    print(write_scale_result(args.scale, args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
