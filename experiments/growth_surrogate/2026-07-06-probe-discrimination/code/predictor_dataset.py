"""Leakage-safe candidate-level datasets for target-specific predictors."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import campaign_schema as CS
import feature_registry as FR


@dataclass(frozen=True)
class PredictorExample:
    candidate_id: str
    feature_stage: CS.ObservationStage
    target_name: str
    features: dict[str, Any]
    target: float


def _scalar(value: Any) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


def _flatten(value: Any, *, prefix: str, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key in sorted(value):
            _flatten(value[key], prefix=f"{prefix}__{key}" if prefix else str(key), out=out)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _flatten(item, prefix=f"{prefix}__{index}", out=out)
    elif _scalar(value):
        out[prefix] = value


def _path_get(row: dict[str, Any], path: str) -> Any:
    value: Any = row
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _group_rows(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["candidate_id"]), []).append(row)
    for candidate_rows in grouped.values():
        candidate_rows.sort(key=lambda row: int(row.get("N", 0)))
    return grouped


def _row_at_horizon(rows: list[dict[str, Any]], horizon: int) -> dict[str, Any] | None:
    return next((row for row in rows if int(row.get("N", -1)) == int(horizon)), None)


COHORTS = ("fit", "confirmatory", "all")


def is_confirmatory(candidate_rows: list[dict[str, Any]]) -> bool:
    """A candidate is in the held-out CONFIRMATORY cohort if ANY of its rows was an
    outcome-blind audit pick (selection_context.excluded_from_fit). Such a candidate
    must never touch model fitting / feature selection / threshold or hyperparameter
    tuning -- ``excluded_from_fit`` on the row is only honoured if the dataset
    builder actually drops it, which is what the ``cohort`` gate below does."""
    for row in candidate_rows:
        sel = row.get("selection_context") or {}
        if bool(sel.get("excluded_from_fit")):
            return True
    return False


def _feature_view(
    rows: list[dict[str, Any]], stage: CS.ObservationStage
) -> dict[str, Any]:
    first = rows[0]
    features: dict[str, Any] = {}
    _flatten(first.get("candidate_genome") or {}, prefix="genome", out=features)
    _flatten(first.get("base_context") or {}, prefix="base", out=features)
    for row in rows:
        horizon = int(row.get("N", 0))
        if horizon > int(stage):
            continue
        prefix = f"n{horizon}"
        _flatten(row.get("features") or {}, prefix=f"{prefix}__features", out=features)
        _flatten(row.get("cost") or {}, prefix=f"{prefix}__cost", out=features)
        _flatten(row.get("broken") or {}, prefix=f"{prefix}__broken", out=features)
    # Registry ALLOWLIST gate (task P2): a key is admitted only if the registry
    # names it (default-deny), so identity/seed/selection fields AND any new
    # unregistered scalar are kept out of the predictor matrix. Raw per-step series
    # are never flattened here at all -- they live under `probe`, storage-only.
    return {k: v for k, v in features.items() if FR.allowed_flat_key(k)}


def _target_value(rows: list[dict[str, Any]], spec: CS.TargetSpec) -> Any:
    if spec.horizon is not None:
        row = _row_at_horizon(rows, spec.horizon)
        return _path_get(row, spec.source_path) if row is not None else None
    for row in reversed(rows):
        value = _path_get(row, spec.source_path)
        if value is not None:
            return value
    return None


def build_examples(
    rows: Iterable[dict[str, Any]],
    *,
    feature_stage: CS.ObservationStage,
    target_name: str,
    cohort: str = "fit",
) -> list[PredictorExample]:
    """Build one row per candidate, refusing target leakage by construction.

    ``cohort`` controls the confirmatory-audit split (task P1):
      * ``fit`` (default): EXCLUDE the outcome-blind confirmatory cohort, so every
        downstream fit / feature-selection / threshold / hyperparameter step is done
        on the non-audit data only -- this is what makes ``excluded_from_fit`` real;
      * ``confirmatory``: ONLY the held-out audit candidates, for the one predeclared
        confirmatory evaluation;
      * ``all``: no cohort filter (diagnostics only).
    """
    if cohort not in COHORTS:
        raise ValueError(f"cohort must be one of {COHORTS}, got {cohort!r}")
    try:
        spec = CS.TARGET_BY_NAME[target_name]
    except KeyError as exc:
        raise ValueError(f"unknown target: {target_name}") from exc
    if spec.label_stage <= feature_stage:
        raise ValueError(
            f"target {target_name} is available at {spec.label_stage.name}; "
            f"it cannot be predicted from {feature_stage.name}")

    examples: list[PredictorExample] = []
    for candidate_id, candidate_rows in sorted(_group_rows(rows).items()):
        confirmatory = is_confirmatory(candidate_rows)
        if cohort == "fit" and confirmatory:
            continue          # held out of every fitting/selection/tuning step
        if cohort == "confirmatory" and not confirmatory:
            continue
        usable = [row for row in candidate_rows if int(row.get("N", 0)) <= int(feature_stage)]
        if feature_stage != CS.ObservationStage.PROPOSAL and not usable:
            continue
        target = _target_value(candidate_rows, spec)
        if target is None:
            continue
        source_rows = usable or candidate_rows[:1]
        examples.append(PredictorExample(
            candidate_id=candidate_id,
            feature_stage=feature_stage,
            target_name=target_name,
            features=_feature_view(source_rows, feature_stage),
            target=float(target),
        ))
    return examples
