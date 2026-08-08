"""Read-only audit for the final growth-predictor data-factory contract.

The audit never rewrites source rows, manifests, or historical checksums.  It
classifies artifacts and reports blockers that must be resolved before a new
multi-day campaign.  The source lanes remain deliberately separate: the
canonical v7 dataset is the fit lane, while an isolated gate-dose pilot is an
external-audit artifact unless a complete typed frontier is present.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
for _path in (str(HERE), str(HERE.parents[4])):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import campaign_schema as CS  # noqa: E402
import predictor_dataset as PD  # noqa: E402
import scale_profile as SPR  # noqa: E402


CANONICAL_LADDER: tuple[int, ...] = (50, 125, 400, 1000)
EARLY_SUMMARY_HORIZON = 50
PRIMARY_TARGETS: tuple[str, ...] = (
    "quality_n400_loss_improvement",
    "retention_n400_anchor_mean_loss_delta",
    "stability_n50_max_loss_spike",
    "cost_n50_step_time",
)


@dataclass(frozen=True)
class RobustScaler:
    """Median/MAD scaler fit only on the supplied training-family values."""

    median: float
    mad: float


def fit_robust_scaler(values: Iterable[float]) -> RobustScaler:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        raise ValueError("cannot fit robust scaler with no finite values")
    center = float(statistics.median(finite))
    deviations = [abs(v - center) for v in finite]
    mad = float(statistics.median(deviations))
    return RobustScaler(center, mad if mad > 1e-12 else 1.0)


def apply_robust_scaler(values: Iterable[float], scaler: RobustScaler) -> list[float]:
    return [(float(v) - scaler.median) / scaler.mad for v in values]


def primary_target_frontiers() -> dict[str, tuple[CS.ObservationStage, CS.ObservationStage]]:
    """Return the four code-backed target frontiers used by the first predictor."""
    expected = {
        "quality_n400_loss_improvement": (
            CS.ObservationStage.AFTER_N50, CS.ObservationStage.AFTER_N400),
        "retention_n400_anchor_mean_loss_delta": (
            CS.ObservationStage.AFTER_N125, CS.ObservationStage.AFTER_N400),
        "stability_n50_max_loss_spike": (
            CS.ObservationStage.PROPOSAL, CS.ObservationStage.AFTER_N50),
        "cost_n50_step_time": (
            CS.ObservationStage.PROPOSAL, CS.ObservationStage.AFTER_N50),
    }
    result: dict[str, tuple[CS.ObservationStage, CS.ObservationStage]] = {}
    for name in PRIMARY_TARGETS:
        spec = CS.TARGET_BY_NAME.get(name)
        if spec is None:
            raise ValueError(f"primary target is absent from registry: {name}")
        result[name] = (spec.earliest_feature_stage, spec.label_stage)
        if result[name] != expected[name]:
            raise ValueError(
                f"target frontier drift for {name}: expected {expected[name]}, "
                f"got {result[name]}"
            )
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    malformed: list[dict[str, Any]] = []
    if not path.exists():
        return rows, [{"line": 0, "error": "missing_file"}]
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            malformed.append({"line": line_number, "error": str(exc)})
            continue
        if not isinstance(value, dict):
            malformed.append({"line": line_number, "error": "row_not_object"})
            continue
        rows.append(value)
    return rows, malformed


def _manifest_ladder(manifest: dict[str, Any]) -> tuple[int, ...]:
    """Flatten a manifest's typed ``(tier, horizon)`` ladder for comparison."""
    return tuple(int(pair[1]) for pair in manifest.get("ladder", ())
                 if isinstance(pair, (list, tuple)) and len(pair) == 2)


def audit_manifests(parent: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize manifests without loading their large membership arrays.

    Historical manifests are immutable evidence.  Their old scale metadata is
    reported as stale rather than rewritten; only row-count mismatches or
    unreadable manifests are hard integrity failures.
    """
    by_generation_horizon: Counter[tuple[str, str]] = Counter(
        (str(row.get("generation_id")), str(row.get("N"))) for row in rows)
    dataset_generations = {
        str(row.get("generation_id")) for row in rows
    }
    records: list[dict[str, Any]] = []
    malformed: list[dict[str, Any]] = []
    for path in sorted(parent.glob("manifest*.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("manifest root is not an object")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            malformed.append({"path": str(path), "error": str(exc)})
            continue
        generation = str(manifest.get("generation_id", "unknown"))
        declared_rows = manifest.get("rows_per_tier") or {}
        declared_by_horizon: dict[str, int] = {}
        for tier, count in declared_rows.items():
            ladder = {str(pair[0]): str(pair[1])
                      for pair in manifest.get("ladder", ())
                      if isinstance(pair, (list, tuple)) and len(pair) == 2}
            if str(tier) in ladder:
                declared_by_horizon[ladder[str(tier)]] = int(count)
        actual_by_horizon = {
            horizon: count for (gen, horizon), count in by_generation_horizon.items()
            if gen == generation
        }
        row_counts_match = declared_by_horizon == actual_by_horizon
        metadata_ladder = tuple(
            int(v) for v in ((manifest.get("scale_meta") or {}).get("probe_ladder") or ())
        )
        records.append({
            "path": str(path),
            "sha256": _sha256(path),
            "generation_id": manifest.get("generation_id"),
            "seed": manifest.get("seed"),
            "manifest_ladder": list(_manifest_ladder(manifest)),
            "metadata_ladder": list(metadata_ladder),
            "manifest_ladder_matches": _manifest_ladder(manifest) == CANONICAL_LADDER,
            "metadata_ladder_matches": metadata_ladder == CANONICAL_LADDER,
            "rows_per_tier": manifest.get("rows_per_tier"),
            "declared_rows_by_horizon": declared_by_horizon,
            "actual_rows_by_horizon": actual_by_horizon,
            "row_counts_match": row_counts_match,
            "generated": manifest.get("generated"),
            "attempts": manifest.get("attempts"),
            "rejects": manifest.get("rejects"),
            "rescue_enabled": manifest.get("rescue_enabled",
                                             manifest.get("rescue_quota", 0) > 0),
            "rescue_quota": manifest.get("rescue_quota", 0),
            "birth_audit_k": (manifest.get("birth_audit") or {}).get("k"),
        })
    return {
        "directory": str(parent),
        "files": records,
        "malformed": malformed,
        "count": len(records),
        "malformed_count": len(malformed),
        "row_count_mismatches": sum(not r["row_counts_match"] for r in records),
        "historical_metadata_ladder_stale": sum(
            not r["metadata_ladder_matches"] for r in records),
        "rescue_enabled_manifests": sum(bool(r["rescue_enabled"]) for r in records),
        "dataset_generations": sorted(dataset_generations),
        "manifest_generations": sorted(
            str(r["generation_id"]) for r in records),
        "missing_manifest_generations": sorted(
            dataset_generations
            - {str(r["generation_id"]) for r in records}),
    }


def _provenance_key(row: dict[str, Any]) -> tuple[str, ...]:
    """A conservative family key; generator seeds are nested, not families."""
    return (
        str(row.get("scale_path_id", row.get("scale", "unknown"))),
        str(row.get("base_ckpt_sha256", "unknown")),
        str(row.get("corpus_id", "unknown")),
        str(row.get("git_sha", "unknown")),
    )


def _is_confirmatory(row: dict[str, Any]) -> bool:
    selection = row.get("selection_context") or {}
    return bool(
        selection.get("excluded_from_fit")
        or selection.get("confirmatory_cohort_member")
        or selection.get("selection_reason") == "outcome_blind_audit"
    )


def disposition(row: dict[str, Any], *, source: str = "canonical") -> str:
    """Classify without mutating the row or inferring missing provenance."""
    if source == "fresh_pilot":
        return "external_audit_eligible"
    # The frozen scale-10 corpus predates schema v7.  It remains a read-only
    # transfer artifact, not a malformed candidate and never a fit row.
    scale = row.get("scale")
    try:
        numeric_scale = float(scale) if scale is not None else None
    except (TypeError, ValueError):
        numeric_scale = None
    if numeric_scale == 10.0 and row.get("dataset_schema_version") != CS.DATASET_SCHEMA_VERSION:
        return "immutable_legacy"
    valid, _ = CS.validate_row(row)
    if not valid:
        return "invalid"
    if _is_confirmatory(row):
        return "external_audit_eligible"
    if numeric_scale is not None and numeric_scale not in (1.0, 10.0):
        return "transfer_eligible"
    return "fit_eligible"


def disposition_counts(rows: Iterable[dict[str, Any]], *, source: str = "canonical") -> Counter:
    return Counter(disposition(row, source=source) for row in rows)


def audit_canonical_dataset(path: Path) -> dict[str, Any]:
    rows, malformed = _read_jsonl(path)
    validity: Counter[str] = Counter()
    invalid_reasons: Counter[str] = Counter()
    horizons: Counter[str] = Counter()
    generations: Counter[str] = Counter()
    scales: Counter[str] = Counter()
    selection_reasons: Counter[str] = Counter()
    families: set[tuple[str, ...]] = set()
    dispositions: Counter[str] = Counter()
    for row in rows:
        valid, reason = CS.validate_row(row)
        validity["valid" if valid else "invalid"] += 1
        if not valid:
            invalid_reasons[reason] += 1
        horizons[str(row.get("N"))] += 1
        generations[str(row.get("generation_id"))] += 1
        scales[str(row.get("scale_path_id", row.get("scale", "unknown")))] += 1
        selection_reasons[str((row.get("selection_context") or {}).get(
            "selection_reason", "missing"))] += 1
        families.add(_provenance_key(row))
        dispositions[disposition(row)] += 1

    quota_by_generation: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        generation = str(row.get("generation_id"))
        horizon = str(row.get("N"))
        quota_by_generation[generation][horizon] += 1

    return {
        "source": "canonical",
        "path": str(path),
        "sha256": _sha256(path) if path.exists() else None,
        "rows": len(rows),
        "malformed_rows": len(malformed),
        "malformed": malformed,
        "validity": dict(validity),
        "invalid_reasons": dict(invalid_reasons),
        "horizons": dict(horizons),
        "generations": dict(generations),
        "scales": dict(scales),
        "selection_reasons": dict(selection_reasons),
        "dispositions": dict(dispositions),
        "provenance_family_count": len(families),
        "rows_by_generation_and_horizon": {
            generation: dict(values) for generation, values in quota_by_generation.items()
        },
        "manifests": audit_manifests(path.parent, rows),
        "canonical_ladder": list(CANONICAL_LADDER),
        "scale_profile_ladder": list(SPR.PROBE_LADDER_RULE.value),
        "ladder_metadata_matches": tuple(SPR.PROBE_LADDER_RULE.value) == CANONICAL_LADDER,
        "primary_targets": list(PRIMARY_TARGETS),
        "target_frontiers": {
            name: [int(frontier[0]), int(frontier[1])]
            for name, frontier in primary_target_frontiers().items()
        },
    }


def audit_fresh_pilot(directory: Path) -> dict[str, Any]:
    manifest_path = directory / "manifest.json"
    observations_path = directory / "observations.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    rows, malformed = _read_jsonl(observations_path)
    keys = [(str(row.get("candidate_id")), str(row.get("policy_id")), int(row.get("N", -1)))
            for row in rows]
    candidate_horizons: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        candidate_horizons[str(row.get("candidate_id"))].add(int(row.get("N", -1)))
    manifest_sha = _sha256(manifest_path) if manifest_path.exists() else None
    manifest_base_sha = manifest.get("base_ckpt_sha256")
    row_base_shas = sorted({str(row.get("base_ckpt_sha256")) for row in rows})
    frontier_complete = bool(rows) and all(
        set(CANONICAL_LADDER).issubset(horizons)
        for horizons in candidate_horizons.values()
    )
    schema_valid = sum(
        1 for row in rows if row.get("dataset_schema_version") == CS.DATASET_SCHEMA_VERSION
    )
    return {
        "source": "fresh_pilot",
        "path": str(directory),
        "manifest_sha256": manifest_sha,
        "manifest_status": manifest.get("status"),
        "manifest_completed_cells": manifest.get("completed_cells"),
        "manifest_total_cells": manifest.get("total_cells"),
        "fresh_cohort": manifest.get("fresh_cohort"),
        "selection_before_outcomes": manifest.get("selection_before_outcomes"),
        "main_dataset_mutated": manifest.get("main_dataset_mutated"),
        "rows": len(rows),
        "malformed_rows": len(malformed),
        "unique_candidates": len(candidate_horizons),
        "duplicate_keys": len(keys) - len(set(keys)),
        "row_base_sha256": row_base_shas,
        "manifest_base_sha256": manifest_base_sha,
        "base_hash_matches": bool(row_base_shas) and row_base_shas == [manifest_base_sha],
        "canonical_schema_rows": schema_valid,
        "frontier_complete": frontier_complete,
        "fit_eligible_rows": 0,
        "disposition": "external_audit_eligible",
        "predictor_ready": False,
        "reason": "isolated pilot lacks a complete canonical v7 feature frontier",
    }


def audit_current(*, dataset: Path, fresh_pilot: Path | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "audit_version": "final_data_factory_audit_1",
        "canonical": audit_canonical_dataset(dataset),
        "fresh_pilot": audit_fresh_pilot(fresh_pilot) if fresh_pilot else None,
        "go_no_go": [],
    }
    canonical = report["canonical"]
    if canonical["malformed_rows"]:
        report["go_no_go"].append("canonical_malformed_rows")
    if canonical["validity"].get("invalid", 0):
        report["go_no_go"].append("canonical_schema_invalid_rows")
    manifests = canonical["manifests"]
    if manifests["malformed_count"]:
        report["go_no_go"].append("canonical_manifest_unreadable")
    if manifests["row_count_mismatches"]:
        report["go_no_go"].append("canonical_manifest_row_count_mismatch")
    if manifests["missing_manifest_generations"]:
        report["go_no_go"].append("canonical_generation_manifest_missing")
    if not canonical["ladder_metadata_matches"]:
        report["go_no_go"].append("stale_scale_profile_ladder")
    if canonical["provenance_family_count"] < 2:
        report["go_no_go"].append("insufficient_independent_provenance_families")
    if report["fresh_pilot"] and not report["fresh_pilot"]["base_hash_matches"]:
        report["go_no_go"].append("fresh_base_hash_mismatch")
    report["status"] = "NO_GO" if report["go_no_go"] else "AUDIT_READY"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fresh-pilot", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None,
                        help="optional report path; source artifacts are never rewritten")
    args = parser.parse_args(argv)
    report = audit_current(dataset=args.dataset, fresh_pilot=args.fresh_pilot)
    payload = json.dumps(report, indent=2, ensure_ascii=True, sort_keys=True)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if report["status"] == "AUDIT_READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
