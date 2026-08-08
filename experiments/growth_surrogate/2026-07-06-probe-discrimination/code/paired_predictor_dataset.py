"""Leakage-safe joins from probe telemetry to paired causal outcomes."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import feature_registry as FR
from causal_protocol import validate_frozen_manifest
from causal_splits import FRACTIONS, split_for_candidate, split_manifest_hash
from evolutionai.runtime.atomic_io import atomic_write_text as _atomic_write_text
from paired_outcome_contract import validate_pair_manifest

PRIMARY_TARGET = "utility_quality_delta"
VALID_FEATURE_HORIZONS = (50, 125, 400)
VALID_SOURCE_HORIZONS = (50, 125, 400, 1000, 3000)
PAIR_COHORT_SHARED_FIELDS = (
    "evaluator_id",
    "compute_budget_id",
    "integration_location_id",
    "identity_map_id",
    "optimizer_config_hash",
    "scheduler_config_hash",
)


@dataclass(frozen=True)
class PairedPredictorExample:
    candidate_id: str
    split: str
    protocol_id: str
    protocol_hash: str
    feature_horizon: int
    split_provenance: str
    fit_eligible: bool
    cohort: str
    features: dict[str, Any]
    target: float


def _parse_jsonl(raw: bytes, *, path: Path) -> list[dict[str, Any]]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 at {path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"row at {path}:{line_number} is not an object")
        rows.append(row)
    return rows


def load_jsonl_snapshot(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read an append-only source once and bind exactly the bytes parsed."""
    path = Path(path)
    raw = path.read_bytes()
    return _parse_jsonl(raw, path=path), {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "byte_length": len(raw),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows, _ = load_jsonl_snapshot(path)
    return rows


def _flatten(value: Any, *, prefix: str, output: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key in sorted(value):
            child = f"{prefix}__{key}" if prefix else str(key)
            _flatten(value[key], prefix=child, output=output)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _flatten(item, prefix=f"{prefix}__{index}", output=output)
    elif value is None or isinstance(value, (bool, int, float, str)):
        output[prefix] = value


def _feature_view(rows: list[dict[str, Any]], feature_horizon: int) -> dict[str, Any]:
    eligible = [row for row in rows if int(row.get("N", -1)) <= feature_horizon]
    if not eligible:
        return {}
    eligible.sort(key=lambda row: int(row.get("N", 0)))
    output: dict[str, Any] = {}
    first = eligible[0]
    _flatten(first.get("candidate_genome") or {}, prefix="genome", output=output)
    _flatten(first.get("base_context") or {}, prefix="base", output=output)
    for row in eligible:
        horizon = int(row["N"])
        prefix = f"n{horizon}"
        _flatten(row.get("features") or {}, prefix=f"{prefix}__features", output=output)
        _flatten(row.get("cost") or {}, prefix=f"{prefix}__cost", output=output)
        _flatten(row.get("broken") or {}, prefix=f"{prefix}__broken", output=output)
        _flatten(
            row.get("anchor_observation") or {},
            prefix=f"{prefix}__anchor",
            output=output,
        )
    return {key: value for key, value in output.items() if FR.allowed_flat_key(key)}


def _row_sha(row: dict[str, Any]) -> str:
    raw = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _lineage(row: dict[str, Any]) -> tuple[Any, ...]:
    genome = json.dumps(row.get("candidate_genome") or {}, sort_keys=True, separators=(",", ":"))
    return (
        genome,
        str(row["base_ckpt_sha256"]),
        str(row["scale_path_id"]),
        str(row["architecture_hash"]),
        int(row["generator_seed"]),
        int(row["dataset_schema_version"]),
    )


def _validate_observation_identity(row: dict[str, Any], candidate_id: str) -> None:
    for field in ("base_ckpt_sha256", "scale_path_id", "architecture_hash"):
        if not isinstance(row.get(field), str) or not row[field]:
            raise ValueError(f"missing observation {field} for {candidate_id}")
    for field in ("generator_seed", "dataset_schema_version"):
        value = row.get(field)
        minimum = 0 if field == "generator_seed" else 1
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"missing or invalid observation {field} for {candidate_id}")
    if not isinstance(row.get("candidate_genome"), dict) or not row["candidate_genome"]:
        raise ValueError(f"missing candidate_genome for {candidate_id}")


def _finite_target(row: dict[str, Any]) -> float | None:
    value = (row.get("outcome") or {}).get(PRIMARY_TARGET)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _validated_protocol(manifest: dict[str, Any]) -> dict[str, Any]:
    valid, reason = validate_frozen_manifest(manifest)
    if not valid:
        raise ValueError(f"invalid frozen protocol: {reason}")
    protocol = dict(manifest["protocol"])
    if protocol.get("split_manifest_hash") != split_manifest_hash():
        raise ValueError("frozen split manifest does not match the active split contract")
    for split in ("train", "calibration", "holdout"):
        observed = float(protocol[f"{split}_fraction"])
        if not math.isclose(observed, FRACTIONS[split], abs_tol=1e-12):
            raise ValueError(f"frozen {split} fraction does not match the split contract")
    return protocol


def _finite_series(value: Any, *, name: str, count: int) -> list[float]:
    if not isinstance(value, list) or len(value) != int(count):
        raise ValueError(f"{name} must contain exactly {count} values")
    result: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{name} contains a non-numeric value")
        item = float(item)
        if not math.isfinite(item):
            raise ValueError(f"{name} contains a non-finite value")
        result.append(item)
    return result


def _validate_causal_outcome(row: dict[str, Any], protocol: dict[str, Any]) -> float:
    treatment = row.get("treatment")
    control = row.get("control")
    if not isinstance(treatment, dict) or not isinstance(control, dict):
        raise ValueError("completed outcome lacks treatment/control evidence")
    if treatment.get("role") != "treatment" or treatment.get("status") != "completed":
        raise ValueError("completed outcome has invalid treatment evidence")
    if control.get("role") != "control" or control.get("status") != "completed":
        raise ValueError("completed outcome has invalid control evidence")
    if control.get("mode") != protocol["control_mode"]:
        raise ValueError("completed outcome control mode mismatch")
    if int(treatment.get("steps", -1)) != int(protocol["post_integration_window_steps"]):
        raise ValueError("completed outcome treatment step budget mismatch")
    if int(control.get("steps", -1)) != int(protocol["control_training_steps"]):
        raise ValueError("completed outcome control step budget mismatch")
    treatment_batch = ((treatment.get("telemetry") or {}).get("run_config") or {}).get("batch_size")
    control_training = control.get("training") or {}
    if (
        int(treatment_batch or -1) != int(protocol["training_batch_size"])
        or int(control_training.get("batch_size", -1)) != int(protocol["training_batch_size"])
        or int(control_training.get("steps", -1)) != int(protocol["control_training_steps"])
    ):
        raise ValueError("completed outcome training batch/budget mismatch")
    checkpoint_sha = str((treatment.get("telemetry") or {}).get("checkpoint_sha256") or "")
    if len(checkpoint_sha) != 64 or any(char not in "0123456789abcdef" for char in checkpoint_sha):
        raise ValueError("completed treatment lacks a valid checkpoint SHA-256")

    batch_count = int(protocol["evaluation_batch_count"])
    treatment_losses = _finite_series(
        treatment.get("validation_losses"),
        name="treatment validation losses",
        count=batch_count,
    )
    control_losses = _finite_series(
        control.get("validation_losses"),
        name="control validation losses",
        count=batch_count,
    )
    treatment_mean = math.fsum(treatment_losses) / batch_count
    control_mean = math.fsum(control_losses) / batch_count
    for name, observed, expected in (
        ("treatment validation mean", treatment.get("validation_mean_loss"), treatment_mean),
        ("control validation mean", control.get("validation_mean_loss"), control_mean),
    ):
        if (
            isinstance(observed, bool)
            or not isinstance(observed, (int, float))
            or not math.isclose(float(observed), expected, rel_tol=1e-9, abs_tol=1e-9)
        ):
            raise ValueError(f"completed outcome {name} mismatch")

    outcome = row.get("outcome") or {}
    deltas = [
        control_loss - treatment_loss
        for control_loss, treatment_loss in zip(control_losses, treatment_losses, strict=True)
    ]
    recorded_deltas = _finite_series(
        outcome.get("per_batch_deltas"),
        name="outcome per-batch deltas",
        count=batch_count,
    )
    if any(
        not math.isclose(observed, expected, rel_tol=1e-9, abs_tol=1e-9)
        for observed, expected in zip(recorded_deltas, deltas, strict=True)
    ):
        raise ValueError("outcome per-batch delta arithmetic mismatch")
    if int(outcome.get("n_batches", -1)) != batch_count:
        raise ValueError("outcome batch count mismatch")
    expected_target = math.fsum(deltas) / batch_count
    recorded_target = _finite_target(row)
    if recorded_target is None or not math.isclose(
        recorded_target, expected_target, rel_tol=1e-9, abs_tol=1e-9
    ):
        raise ValueError("utility_quality_delta arithmetic mismatch")
    return expected_target


def _acquire_materialize_lock(lock_path: Path) -> Any:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"predictor artifact writer already active: {lock_path}") from exc
    return handle


def _require_pair_lineage(
    *,
    candidate_id: str,
    deepest: dict[str, Any],
    outcome: dict[str, Any],
    protocol: dict[str, Any],
) -> None:
    shared = dict((outcome.get("pair_manifest") or {}).get("shared") or {})
    expected = {
        "scale_path_id": str(deepest.get("scale_path_id") or ""),
        "base_checkpoint_sha256": str(deepest.get("base_ckpt_sha256") or ""),
        "architecture_fingerprint": str(deepest.get("architecture_hash") or ""),
        "candidate_birth_seed": int(deepest["generator_seed"]),
        "schema_version": int(deepest["dataset_schema_version"]),
        "protocol_id": str(protocol["protocol_id"]),
        "data_stream_id": str(protocol["evaluation_stream_id"]),
    }
    for field, value in expected.items():
        observed = shared.get(field)
        if field in {"candidate_birth_seed", "schema_version"}:
            if not isinstance(observed, int) or isinstance(observed, bool):
                raise ValueError(f"pair lineage {field} has an invalid identity type")
        elif not isinstance(observed, str):
            raise ValueError(f"pair lineage {field} has an invalid identity type")
        if observed != value:
            raise ValueError(
                f"pair lineage {field} mismatch for {candidate_id}: "
                f"pair={observed!r}, observation={value!r}"
            )
    if expected["scale_path_id"] != str(protocol["scale_path_id"]):
        raise ValueError(f"observation scale mismatch for {candidate_id}")
    if expected["base_checkpoint_sha256"] != str(protocol["base_checkpoint_sha256"]):
        raise ValueError(f"observation base checkpoint mismatch for {candidate_id}")
    if expected["schema_version"] != int(protocol["schema_version"]):
        raise ValueError(f"observation schema mismatch for {candidate_id}")


def _cohort_contract(candidate_id: str, rows: list[dict[str, Any]]) -> bool:
    is_confirmatory = False
    for row in rows:
        context = row.get("selection_context") or {}
        has_excluded = "excluded_from_fit" in context
        has_member = "confirmatory_cohort_member" in context
        if not has_excluded or not has_member:
            raise ValueError(f"missing cohort flags for {candidate_id}")
        excluded = context["excluded_from_fit"]
        member = context["confirmatory_cohort_member"]
        if not isinstance(excluded, bool) or not isinstance(member, bool):
            raise ValueError(f"cohort membership requires Boolean cohort flags for {candidate_id}")
        if has_excluded and has_member and excluded != member:
            raise ValueError(f"confirmatory/excluded flag mismatch for {candidate_id}")
        is_confirmatory = is_confirmatory or excluded or member
    return is_confirmatory


def build_examples(
    observations: Iterable[dict[str, Any]],
    outcomes: Iterable[dict[str, Any]],
    *,
    feature_horizon: int,
    frozen_manifest: dict[str, Any],
) -> list[PairedPredictorExample]:
    """Join one frozen paired outcome to telemetry visible by a horizon."""
    if int(feature_horizon) not in VALID_FEATURE_HORIZONS:
        raise ValueError(
            f"feature_horizon must be one of {VALID_FEATURE_HORIZONS}, got {feature_horizon}"
        )
    protocol = _validated_protocol(frozen_manifest)
    frozen_hash = str(frozen_manifest["protocol_hash"])
    grouped: dict[str, list[dict[str, Any]]] = {}
    observation_keys: set[tuple[str, int]] = set()
    for row in observations:
        raw_candidate_id = row.get("candidate_id")
        if not isinstance(raw_candidate_id, str) or not raw_candidate_id.strip():
            raise ValueError("observation row has missing or invalid candidate_id")
        candidate_id = raw_candidate_id
        _validate_observation_identity(row, candidate_id)
        horizon = int(row.get("N", -1))
        if horizon not in VALID_SOURCE_HORIZONS:
            raise ValueError(f"unsupported observation horizon N{horizon} for {candidate_id}")
        key = (candidate_id, horizon)
        if key in observation_keys:
            raise ValueError(f"duplicate observation horizon: {key}")
        observation_keys.add(key)
        grouped.setdefault(candidate_id, []).append(row)

    completed: dict[str, dict[str, Any]] = {}
    completed_targets: dict[str, float] = {}
    protocols: set[tuple[str, str]] = set()
    cohort_conditions: dict[str, str] | None = None
    for row in outcomes:
        if row.get("record_type") != "post_integration_pair":
            continue
        protocol_id = str(row.get("protocol_id", ""))
        protocol_hash = str(row.get("protocol_hash", ""))
        if protocol_id != str(protocol["protocol_id"]) or protocol_hash != frozen_hash:
            raise ValueError("paired outcome does not match the frozen protocol")
        if row.get("status") != "completed":
            continue
        target = _finite_target(row)
        if target is None:
            raise ValueError("completed paired outcome has no finite primary target")
        recomputed_target = _validate_causal_outcome(row, protocol)
        candidate_id = row.get("candidate_id")
        if (
            not isinstance(candidate_id, str)
            or not candidate_id
            or not protocol_id
            or not protocol_hash
        ):
            raise ValueError("completed outcome lacks candidate/protocol identity")
        valid_pair, reason = validate_pair_manifest(row.get("pair_manifest") or {})
        if not valid_pair:
            raise ValueError(f"invalid pair manifest for {candidate_id}: {reason}")
        pair = row["pair_manifest"]
        if str(row.get("scale_path_id") or "") != str(protocol["scale_path_id"]):
            raise ValueError(f"top-level scale mismatch for {candidate_id}")
        if (
            pair.get("candidate_id") != candidate_id
            or str((pair.get("shared") or {}).get("protocol_id")) != protocol_id
        ):
            raise ValueError(f"paired-outcome identity mismatch for {candidate_id}")
        shared = pair["shared"]
        current_conditions: dict[str, str] = {}
        for field in PAIR_COHORT_SHARED_FIELDS:
            value = shared.get(field)
            if not isinstance(value, str) or not value:
                raise ValueError(f"pair shared condition {field} is invalid for {candidate_id}")
            if field in {"optimizer_config_hash", "scheduler_config_hash"} and (
                len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
            ):
                raise ValueError(f"pair shared condition {field} is invalid for {candidate_id}")
            current_conditions[field] = value
        if cohort_conditions is None:
            cohort_conditions = current_conditions
        else:
            for field, expected in cohort_conditions.items():
                if current_conditions[field] != expected:
                    raise ValueError(
                        f"pair shared condition {field} varies within the frozen cohort"
                    )
        if candidate_id in completed:
            raise ValueError(f"duplicate paired outcome for candidate {candidate_id}")
        completed[candidate_id] = row
        completed_targets[candidate_id] = recomputed_target
        protocols.add((protocol_id, protocol_hash))
    if len(protocols) > 1:
        raise ValueError(f"mixed paired-outcome protocols are forbidden: {sorted(protocols)}")

    examples: list[PairedPredictorExample] = []
    for candidate_id, outcome in sorted(completed.items()):
        candidate_rows = grouped.get(candidate_id)
        if not candidate_rows:
            raise ValueError(f"paired outcome has no probe observations: {candidate_id}")
        lineages = {_lineage(row) for row in candidate_rows}
        if len(lineages) != 1:
            raise ValueError(f"inconsistent observation lineage for {candidate_id}")
        deepest = max(candidate_rows, key=lambda row: int(row.get("N", -1)))
        deepest_horizon = int(deepest.get("N", -1))
        if deepest_horizon < int(protocol["source_min_horizon"]):
            raise ValueError(
                f"deepest source N{deepest_horizon} is below source_min_horizon "
                f"N{protocol['source_min_horizon']} for {candidate_id}"
            )
        _require_pair_lineage(
            candidate_id=candidate_id,
            deepest=deepest,
            outcome=outcome,
            protocol=protocol,
        )
        if str(outcome.get("source_row_sha256")) != _row_sha(deepest):
            raise ValueError(f"source row hash mismatch for {candidate_id}")
        expected_split = split_for_candidate(candidate_id)
        outcome_split = str(outcome.get("split", ""))
        if outcome_split != expected_split:
            raise ValueError(
                f"split mismatch for {candidate_id}: outcome={outcome_split!r}, "
                f"identity_contract={expected_split!r}"
            )
        stamped = [
            (row.get("selection_context") or {}).get("permanent_split") for row in candidate_rows
        ]
        present = [value for value in stamped if value is not None]
        if present and len(present) != len(stamped):
            raise ValueError(f"partially stamped split provenance for {candidate_id}")
        observed_splits = {str(value) for value in present}
        if observed_splits and observed_splits != {expected_split}:
            raise ValueError(
                f"split mismatch for {candidate_id}: observations={sorted(observed_splits)}, "
                f"identity_contract={expected_split!r}"
            )
        features = _feature_view(candidate_rows, int(feature_horizon))
        if not features:
            raise ValueError(
                f"candidate {candidate_id} has no registered features by N{feature_horizon}"
            )
        excluded = _cohort_contract(candidate_id, candidate_rows)
        examples.append(
            PairedPredictorExample(
                candidate_id=candidate_id,
                split=expected_split,
                protocol_id=str(outcome["protocol_id"]),
                protocol_hash=str(outcome["protocol_hash"]),
                feature_horizon=int(feature_horizon),
                split_provenance="stamped" if present else "derived",
                fit_eligible=not excluded,
                cohort="confirmatory" if excluded else "fit",
                features=features,
                target=completed_targets[candidate_id],
            )
        )
    return examples


def materialize(
    *,
    observation_paths: list[Path],
    outcome_path: Path,
    protocol_path: Path,
    output_path: Path,
    feature_horizon: int,
) -> dict[str, Any]:
    observations: list[dict[str, Any]] = []
    observation_sources: list[dict[str, Any]] = []
    for path in observation_paths:
        rows, source = load_jsonl_snapshot(path)
        observations.extend(rows)
        observation_sources.append(source)
    outcomes, outcome_source = load_jsonl_snapshot(outcome_path)
    protocol_raw = Path(protocol_path).read_bytes()
    frozen_manifest = json.loads(protocol_raw.decode("utf-8"))
    protocol_source = {
        "path": str(Path(protocol_path).resolve()),
        "sha256": hashlib.sha256(protocol_raw).hexdigest(),
        "byte_length": len(protocol_raw),
    }
    examples = build_examples(
        observations,
        outcomes,
        feature_horizon=feature_horizon,
        frozen_manifest=frozen_manifest,
    )
    fit_examples = [
        example for example in examples if example.fit_eligible and example.split != "holdout"
    ]
    holdout_examples = [
        example for example in examples if example.fit_eligible and example.split == "holdout"
    ]
    confirmatory_examples = [example for example in examples if not example.fit_eligible]
    output_path = Path(output_path)
    holdout_path = output_path.with_name(f"{output_path.stem}.holdout{output_path.suffix}")
    confirmatory_path = output_path.with_name(
        f"{output_path.stem}.confirmatory{output_path.suffix}"
    )
    lock_path = output_path.with_name(f".{output_path.name}.lock")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = _acquire_materialize_lock(lock_path)
    try:
        sealed_payloads = {
            holdout_path: {
                "artifact_schema": 1,
                "cohort": "holdout",
                "examples": [asdict(example) for example in holdout_examples],
            },
            confirmatory_path: {
                "artifact_schema": 1,
                "cohort": "confirmatory",
                "examples": [asdict(example) for example in confirmatory_examples],
            },
        }
        partial_paths = (holdout_path, confirmatory_path)
        if output_path.exists():
            raise FileExistsError(f"immutable predictor artifact already exists: {output_path}")
        for path in partial_paths:
            path.unlink(missing_ok=True)
        for path, sealed_payload in sealed_payloads.items():
            _atomic_write_text(
                path,
                json.dumps(sealed_payload, indent=2, sort_keys=True) + "\n",
            )
        payload = {
            "artifact_schema": 3,
            "primary_target": PRIMARY_TARGET,
            "feature_horizon": int(feature_horizon),
            "frozen_protocol": {
                **protocol_source,
                "protocol_id": frozen_manifest["protocol"]["protocol_id"],
                "protocol_hash": frozen_manifest["protocol_hash"],
            },
            "observation_sources": observation_sources,
            "outcome_source": outcome_source,
            "counts": {
                split: sum(example.split == split for example in examples)
                for split in ("train", "calibration", "holdout")
            },
            "fit_counts": {
                split: sum(example.split == split and example.fit_eligible for example in examples)
                for split in ("train", "calibration", "holdout")
            },
            "confirmatory_count": sum(not example.fit_eligible for example in examples),
            "sealed_files": {
                "holdout": {
                    "path": str(holdout_path.resolve()),
                    "sha256": _sha256(holdout_path),
                    "count": len(holdout_examples),
                },
                "confirmatory": {
                    "path": str(confirmatory_path.resolve()),
                    "sha256": _sha256(confirmatory_path),
                    "count": len(confirmatory_examples),
                },
            },
            "outcome_status_counts": {
                status: sum(
                    row.get("record_type") == "post_integration_pair"
                    and str(row.get("status")) == status
                    for row in outcomes
                )
                for status in sorted(
                    {
                        str(row.get("status"))
                        for row in outcomes
                        if row.get("record_type") == "post_integration_pair"
                    }
                )
            },
            "examples": [asdict(example) for example in fit_examples],
        }
        _atomic_write_text(output_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return payload
    except Exception:
        if not output_path.exists():
            for path in (holdout_path, confirmatory_path):
                path.unlink(missing_ok=True)
        raise
    finally:
        lock_handle.close()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
