#!/usr/bin/env python3
"""Train the first paired-utility XGBoost without opening the holdout split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from causal_protocol import validate_frozen_manifest
from evolutionai.runtime.atomic_io import atomic_write_text, fsync_dir

MIN_TRAIN_ROWS = 30
MIN_CALIBRATION_ROWS = 5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _finite_target_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    return _finite_number(value)


def fit_encoder(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({key for row in rows for key in row["features"]})
    numeric: dict[str, float] = {}
    categorical: dict[str, list[str]] = {}
    for key in keys:
        values = [row["features"].get(key) for row in rows]
        numbers = [_finite_number(value) for value in values]
        finite = [value for value in numbers if value is not None]
        strings = sorted({str(value) for value in values if isinstance(value, str)})
        if strings:
            categorical[key] = strings
        elif finite:
            numeric[key] = float(np.median(np.asarray(finite, dtype=np.float64)))
    feature_names: list[str] = []
    for key in sorted(numeric):
        feature_names.extend([key, f"{key}__missing"])
    for key in sorted(categorical):
        feature_names.extend(f"{key}=={value}" for value in categorical[key])
        feature_names.append(f"{key}==__unknown__")
    return {
        "numeric_medians": numeric,
        "categorical_values": categorical,
        "feature_names": feature_names,
    }


def transform(rows: list[dict[str, Any]], encoder: dict[str, Any]) -> np.ndarray:
    matrix: list[list[float]] = []
    for row in rows:
        features = row["features"]
        values: list[float] = []
        for key, median in sorted(encoder["numeric_medians"].items()):
            number = _finite_number(features.get(key))
            values.extend([float(median if number is None else number), float(number is None)])
        for key, categories in sorted(encoder["categorical_values"].items()):
            raw = features.get(key)
            text = str(raw) if isinstance(raw, str) else None
            values.extend(float(text == category) for category in categories)
            values.append(float(text is not None and text not in categories))
        matrix.append(values)
    return np.asarray(matrix, dtype=np.float32)


def validate_sealed_files(payload: dict[str, Any]) -> dict[str, int]:
    """Verify the required sealed files without opening cohort contents."""
    sealed_files = payload.get("sealed_files") or {}
    if set(sealed_files) != {"holdout", "confirmatory"}:
        raise ValueError("sealed_files must contain exactly holdout and confirmatory")
    counts: dict[str, int] = {}
    paths: set[Path] = set()
    for cohort in ("holdout", "confirmatory"):
        sealed = sealed_files[cohort]
        path = Path(str(sealed.get("path", "")))
        expected_hash = sealed.get("sha256")
        count = sealed.get("count")
        if not path.is_file() or not isinstance(expected_hash, str):
            raise ValueError(f"sealed {cohort} file is missing")
        resolved = path.resolve()
        if resolved in paths:
            raise ValueError("sealed cohort paths must be distinct")
        paths.add(resolved)
        if _sha256(path) != expected_hash:
            raise ValueError(f"sealed {cohort} hash mismatch")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"sealed {cohort} count is invalid")
        counts[cohort] = count
    return counts


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def _spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 3:
        return None
    left_ranks = _rank(left)
    right_ranks = _rank(right)
    if np.ptp(left_ranks) == 0.0 or np.ptp(right_ranks) == 0.0:
        return None
    value = float(np.corrcoef(left_ranks, right_ranks)[0, 1])
    return value if math.isfinite(value) else None


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    error = predicted - actual
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "spearman": _spearman(predicted, actual),
    }


def require_unique_candidates(rows: list[dict[str, Any]], *, split: str) -> set[str]:
    """Return candidate identities after rejecting duplicated or invalid labels."""
    identities: set[str] = set()
    for row in rows:
        candidate_id = row.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError(f"{split} row has no valid candidate_id")
        if candidate_id in identities:
            raise ValueError(f"duplicate candidate label in {split}: {candidate_id}")
        identities.add(candidate_id)
    return identities


def _best_iteration_end(model: Any) -> int:
    best_iteration = getattr(model, "best_iteration", None)
    if not isinstance(best_iteration, int) or isinstance(best_iteration, bool):
        raise ValueError("XGBoost model has no valid best_iteration")
    if best_iteration < 0:
        raise ValueError("XGBoost best_iteration must be non-negative")
    return best_iteration + 1


def predict_best_iteration(model: Any, matrix: Any) -> np.ndarray:
    """Predict with exactly the trees selected by early stopping."""
    return np.asarray(model.predict(matrix, iteration_range=(0, _best_iteration_end(model))))


def slice_best_iteration(model: Any) -> Any:
    """Return a booster containing exactly the early-stopping winner."""
    return model[: _best_iteration_end(model)]


def publish_model_artifact(
    *,
    output_dir: Path,
    model: Any,
    encoder: dict[str, Any],
    report: dict[str, Any],
    dataset_path: Path,
    dataset_sha256: str,
    protocol_id: str,
    protocol_hash: str,
) -> None:
    """Atomically publish one immutable model artifact with complete input lineage."""
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"model artifact already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        model.save_model(temporary / "model.ubj")
        atomic_write_text(
            temporary / "encoder.json",
            json.dumps(encoder, allow_nan=False, indent=2, sort_keys=True) + "\n",
        )
        atomic_write_text(
            temporary / "report.json",
            json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
        )
        for path in temporary.iterdir():
            if path.is_file():
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
        files = {path.name: _sha256(path) for path in sorted(temporary.iterdir()) if path.is_file()}
        if _sha256(dataset_path) != dataset_sha256:
            raise ValueError("predictor dataset changed after the training snapshot was read")
        artifact = {
            "artifact_schema": 1,
            "dataset_path": str(Path(dataset_path).resolve()),
            "dataset_sha256": dataset_sha256,
            "protocol_id": str(protocol_id),
            "protocol_hash": str(protocol_hash),
            "files": files,
        }
        atomic_write_text(
            temporary / "artifact.json",
            json.dumps(artifact, allow_nan=False, indent=2, sort_keys=True) + "\n",
        )
        fsync_dir(temporary)
        os.replace(temporary, output)
        fsync_dir(output.parent)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _ridge_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    *,
    penalty: float = 10.0,
) -> np.ndarray:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    train_scaled = (x_train - mean) / std
    eval_scaled = (x_eval - mean) / std
    intercept = float(y_train.mean())
    gram = train_scaled.T @ train_scaled
    weights = np.linalg.solve(
        gram + float(penalty) * np.eye(gram.shape[0]),
        train_scaled.T @ (y_train - intercept),
    )
    return np.asarray(eval_scaled @ weights + intercept, dtype=np.float32)


def main() -> int:
    args = parse_args()
    dataset_raw = args.dataset.read_bytes()
    payload = json.loads(dataset_raw.decode("utf-8"))
    dataset_sha256 = hashlib.sha256(dataset_raw).hexdigest()
    if int(payload.get("artifact_schema", 0)) != 3:
        print("refusing: predictor artifact must use sealed schema 3")
        return 2
    if payload.get("primary_target") != "utility_quality_delta":
        print("refusing: dataset primary target is not utility_quality_delta")
        return 2
    examples = list(payload.get("examples") or [])
    train = [
        row for row in examples if row.get("split") == "train" and bool(row.get("fit_eligible"))
    ]
    calibration = [
        row
        for row in examples
        if row.get("split") == "calibration" and bool(row.get("fit_eligible"))
    ]
    frozen_protocol = payload.get("frozen_protocol") or {}
    if not all(
        frozen_protocol.get(key) for key in ("path", "sha256", "protocol_id", "protocol_hash")
    ):
        print("refusing: predictor artifact lacks frozen protocol identity")
        return 2
    protocol_path = Path(str(frozen_protocol["path"]))
    if not protocol_path.is_file() or _sha256(protocol_path) != frozen_protocol["sha256"]:
        print("refusing: frozen protocol artifact hash mismatch")
        return 2
    try:
        protocol_manifest = json.loads(protocol_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"refusing: cannot read frozen protocol: {exc}")
        return 2
    protocol_valid, protocol_reason = validate_frozen_manifest(protocol_manifest)
    if not protocol_valid:
        print(f"refusing: invalid frozen protocol: {protocol_reason}")
        return 2
    if (
        frozen_protocol["protocol_id"] != protocol_manifest["protocol"]["protocol_id"]
        or frozen_protocol["protocol_hash"] != protocol_manifest["protocol_hash"]
    ):
        print("refusing: embedded frozen protocol identity mismatch")
        return 2
    try:
        sealed_counts = validate_sealed_files(payload)
    except ValueError as exc:
        print(f"refusing: {exc}")
        return 2
    holdout_count = sealed_counts["holdout"]
    confirmatory_count = sealed_counts["confirmatory"]
    if any(row.get("split") == "holdout" for row in examples):
        print("refusing: unsealed holdout rows are present in the training artifact")
        return 2
    if any(not bool(row.get("fit_eligible")) for row in examples):
        print("refusing: confirmatory rows are present in the training artifact")
        return 2
    if any(
        row.get("protocol_id") != frozen_protocol["protocol_id"]
        or row.get("protocol_hash") != frozen_protocol["protocol_hash"]
        or int(row.get("feature_horizon", -1)) != int(payload["feature_horizon"])
        or _finite_target_number(row.get("target")) is None
        for row in examples
    ):
        print("refusing: training example protocol, horizon, or target mismatch")
        return 2
    if any(row.get("fit_eligible") is not True for row in examples):
        print("refusing: fit_eligible must be the JSON Boolean true")
        return 2
    try:
        train_ids = require_unique_candidates(train, split="train")
        calibration_ids = require_unique_candidates(calibration, split="calibration")
    except ValueError as exc:
        print(f"refusing: {exc}")
        return 2
    if train_ids & calibration_ids:
        print("refusing: candidate identity appears in both train and calibration")
        return 2
    ready = len(train) >= MIN_TRAIN_ROWS and len(calibration) >= MIN_CALIBRATION_ROWS
    print(
        json.dumps(
            {
                "event": "preflight",
                "train": len(train),
                "calibration": len(calibration),
                "sealed_holdout": holdout_count,
                "sealed_confirmatory": confirmatory_count,
                "ready": ready,
                "holdout_opened": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not args.execute:
        return 0
    if not ready:
        print(
            f"not enough paired labels: need train>={MIN_TRAIN_ROWS} and "
            f"calibration>={MIN_CALIBRATION_ROWS}"
        )
        return 3
    try:
        import xgboost as xgb
    except ImportError:
        print("xgboost is not installed in this environment; install it before --execute")
        return 4

    encoder = fit_encoder(train)
    x_train = transform(train, encoder)
    x_calibration = transform(calibration, encoder)
    y_train = np.asarray([row["target"] for row in train], dtype=np.float32)
    y_calibration = np.asarray([row["target"] for row in calibration], dtype=np.float32)
    train_matrix = xgb.DMatrix(x_train, label=y_train, feature_names=encoder["feature_names"])
    calibration_matrix = xgb.DMatrix(
        x_calibration, label=y_calibration, feature_names=encoder["feature_names"]
    )
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "max_depth": 2,
        "eta": 0.03,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "lambda": 10.0,
        "alpha": 1.0,
        "seed": 42,
        "nthread": 4,
    }
    model = xgb.train(
        params,
        train_matrix,
        num_boost_round=500,
        evals=[(train_matrix, "train"), (calibration_matrix, "calibration")],
        early_stopping_rounds=30,
        verbose_eval=False,
    )
    predictions = predict_best_iteration(model, calibration_matrix)
    best_model = slice_best_iteration(model)
    baseline = np.full_like(y_calibration, float(np.mean(y_train)))
    ridge_predictions = _ridge_predict(x_train, y_train, x_calibration)
    report = {
        "model": "xgboost_shallow_regularized",
        "target": payload["primary_target"],
        "feature_horizon": payload["feature_horizon"],
        "train_rows": len(train),
        "calibration_rows": len(calibration),
        "sealed_holdout_rows": holdout_count,
        "holdout_opened": False,
        "best_iteration": int(model.best_iteration),
        "saved_boost_rounds": _best_iteration_end(model),
        "xgboost_params": params,
        "maximum_boost_rounds": 500,
        "early_stopping_rounds": 30,
        "combined_metrics": _metrics(y_calibration, predictions),
        "ridge_baseline_metrics": _metrics(y_calibration, ridge_predictions),
        "train_mean_baseline_metrics": _metrics(y_calibration, baseline),
        "feature_count": len(encoder["feature_names"]),
        "admission_status": "diagnostic_only",
    }
    publish_model_artifact(
        output_dir=args.output_dir,
        model=best_model,
        encoder=encoder,
        report=report,
        dataset_path=args.dataset,
        dataset_sha256=dataset_sha256,
        protocol_id=frozen_protocol["protocol_id"],
        protocol_hash=frozen_protocol["protocol_hash"],
    )
    print(json.dumps(report, allow_nan=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
