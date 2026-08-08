"""Frozen, hashable launch parameters for the causal data campaign.

The values in this contract are scientific protocol decisions, not runner
defaults. A campaign must provide them explicitly before its manifest can be
marked launchable.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, asdict
from typing import Any, Mapping


PROTOCOL_CONTRACT_VERSION = 1
N3000_STRATA = ("finite_tail", "top_finite", "bottom_finite", "random_finite")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class FrozenCausalProtocol:
    protocol_id: str
    scale_path_id: str
    base_checkpoint_sha256: str
    post_integration_window_steps: int
    control_training_steps: int
    training_batch_size: int
    source_min_horizon: int
    control_mode: str
    evaluation_stream_id: str
    evaluation_batch_count: int
    n3000_fraction: float
    n3000_strata: tuple[tuple[str, float], ...]
    control_max_attempts: int
    control_failure_status: str
    storage_max_bytes: int
    checkpoint_max_bytes: int
    backpressure_policy: str
    primary_admission_metric: str
    admission_min_ci_lower_bound: float
    review_interval_completed_candidates: int
    environment_hash: str
    split_manifest_hash: str
    train_fraction: float
    calibration_fraction: float
    holdout_fraction: float
    schema_version: int


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ).encode("utf-8")


def protocol_hash(protocol: FrozenCausalProtocol) -> str:
    payload = asdict(protocol)
    payload["n3000_strata"] = list(protocol.n3000_strata)
    return hashlib.sha256(_canonical({
        "contract_version": PROTOCOL_CONTRACT_VERSION,
        **payload,
    })).hexdigest()


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def validate_protocol(protocol: FrozenCausalProtocol) -> tuple[bool, str]:
    """Validate every launch parameter without choosing a default."""
    if not protocol.protocol_id or not protocol.scale_path_id:
        return False, "missing_protocol_or_scale_id"
    if not _valid_sha(protocol.base_checkpoint_sha256):
        return False, "invalid_base_checkpoint_sha256"
    if not _valid_sha(protocol.environment_hash):
        return False, "invalid_environment_hash"
    if not _valid_sha(protocol.split_manifest_hash):
        return False, "invalid_split_manifest_hash"
    if int(protocol.post_integration_window_steps) <= 0:
        return False, "invalid_post_integration_window"
    if int(protocol.control_training_steps) != int(protocol.post_integration_window_steps):
        return False, "unmatched_control_training_window"
    if int(protocol.training_batch_size) <= 0:
        return False, "invalid_training_batch_size"
    if int(protocol.source_min_horizon) not in (400, 1000, 3000):
        return False, "invalid_source_min_horizon"
    if protocol.control_mode != "continued_base":
        return False, "unsupported_control_mode"
    if not protocol.evaluation_stream_id:
        return False, "missing_evaluation_stream_id"
    if int(protocol.evaluation_batch_count) <= 0:
        return False, "invalid_evaluation_batch_count"
    if not (0.0 < float(protocol.n3000_fraction) <= 1.0):
        return False, "invalid_n3000_fraction"
    strata = dict(protocol.n3000_strata)
    if set(strata) != set(N3000_STRATA):
        return False, "n3000_strata_keys_mismatch"
    if any(float(strata[name]) <= 0.0 for name in N3000_STRATA):
        return False, "n3000_strata_requires_positive_probability"
    if abs(sum(float(strata[name]) for name in N3000_STRATA) - 1.0) > 1e-9:
        return False, "n3000_strata_not_normalized"
    if int(protocol.control_max_attempts) <= 0:
        return False, "invalid_control_max_attempts"
    if not protocol.control_failure_status:
        return False, "missing_control_failure_status"
    if int(protocol.storage_max_bytes) <= 0 or int(protocol.checkpoint_max_bytes) <= 0:
        return False, "invalid_storage_limits"
    if protocol.backpressure_policy != "pause_at_atomic_record":
        return False, "unsupported_backpressure_policy"
    if protocol.primary_admission_metric != "utility_quality_delta":
        return False, "missing_primary_admission_metric"
    if float(protocol.admission_min_ci_lower_bound) < 0.0:
        return False, "invalid_admission_ci_gate"
    if int(protocol.review_interval_completed_candidates) <= 0:
        return False, "invalid_review_interval"
    split_total = (
        float(protocol.train_fraction)
        + float(protocol.calibration_fraction)
        + float(protocol.holdout_fraction)
    )
    if any(value <= 0.0 for value in (
        protocol.train_fraction, protocol.calibration_fraction,
        protocol.holdout_fraction,
    )) or abs(split_total - 1.0) > 1e-9:
        return False, "split_fractions_not_normalized"
    if int(protocol.schema_version) <= 0:
        return False, "invalid_schema_version"
    return True, "ok"


def freeze_protocol(protocol: FrozenCausalProtocol) -> dict[str, Any]:
    """Return a JSON-ready immutable manifest or fail closed."""
    valid, reason = validate_protocol(protocol)
    if not valid:
        raise ValueError(f"cannot freeze invalid causal protocol: {reason}")
    payload = asdict(protocol)
    payload["n3000_strata"] = [list(item) for item in protocol.n3000_strata]
    return {
        "protocol_contract_version": PROTOCOL_CONTRACT_VERSION,
        "protocol_hash": protocol_hash(protocol),
        "protocol": payload,
    }


def validate_frozen_manifest(manifest: Mapping[str, Any]) -> tuple[bool, str]:
    """Validate a serialized frozen manifest and its deterministic hash."""
    if int(manifest.get("protocol_contract_version", -1)) != PROTOCOL_CONTRACT_VERSION:
        return False, "unsupported_protocol_contract_version"
    raw = manifest.get("protocol")
    if not isinstance(raw, Mapping):
        return False, "missing_protocol_payload"
    try:
        fields = dict(raw)
        raw_strata = fields.pop("n3000_strata")
        protocol = FrozenCausalProtocol(
            **fields,
            n3000_strata=tuple(tuple(item) for item in raw_strata),
        )
    except (KeyError, TypeError, ValueError):
        return False, "malformed_protocol_payload"
    valid, reason = validate_protocol(protocol)
    if not valid:
        return False, reason
    if manifest.get("protocol_hash") != protocol_hash(protocol):
        return False, "protocol_hash_mismatch"
    return True, "ok"
