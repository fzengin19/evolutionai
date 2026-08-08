"""Immutable identity contract for a treatment/control outcome pair.

This module does not choose the post-integration training window or a retry
policy. Those are protocol decisions. It only prevents a runner from claiming
that two outcomes are paired when their shared experimental conditions differ.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

PAIR_CONTRACT_VERSION = 1
_SHARED_KEYS = (
    "scale_path_id",
    "base_checkpoint_sha256",
    "architecture_fingerprint",
    "candidate_birth_seed",
    "data_stream_id",
    "evaluator_id",
    "compute_budget_id",
    "integration_location_id",
    "identity_map_id",
    "optimizer_config_hash",
    "scheduler_config_hash",
    "protocol_id",
    "schema_version",
)


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def build_pair_manifest(
    *,
    candidate_id: str,
    scale_path_id: str,
    base_checkpoint_sha256: str,
    architecture_fingerprint: str,
    candidate_birth_seed: int,
    data_stream_id: str,
    evaluator_id: str,
    compute_budget_id: str,
    integration_location_id: str,
    identity_map_id: str,
    optimizer_config_hash: str,
    scheduler_config_hash: str,
    protocol_id: str,
    schema_version: int,
) -> dict[str, Any]:
    """Build a deterministic treatment/control identity manifest."""
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("candidate_id must be non-empty text")
    if (
        not isinstance(candidate_birth_seed, int)
        or isinstance(candidate_birth_seed, bool)
        or candidate_birth_seed < 0
    ):
        raise ValueError("candidate_birth_seed must be a non-negative integer")
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version < 1
    ):
        raise ValueError("schema_version must be a positive integer")
    text_fields = {
        "scale_path_id": scale_path_id,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "architecture_fingerprint": architecture_fingerprint,
        "data_stream_id": data_stream_id,
        "evaluator_id": evaluator_id,
        "compute_budget_id": compute_budget_id,
        "integration_location_id": integration_location_id,
        "identity_map_id": identity_map_id,
        "optimizer_config_hash": optimizer_config_hash,
        "scheduler_config_hash": scheduler_config_hash,
        "protocol_id": protocol_id,
    }
    if any(not isinstance(value, str) or not value for value in text_fields.values()):
        raise ValueError("pair shared text identities must be non-empty strings")
    shared = {
        **text_fields,
        "candidate_birth_seed": candidate_birth_seed,
        "schema_version": schema_version,
    }
    protocol_hash = _sha256({"contract_version": PAIR_CONTRACT_VERSION, **shared})
    pair_id = _sha256({"candidate_id": str(candidate_id), "protocol_hash": protocol_hash})
    return {
        "pair_contract_version": PAIR_CONTRACT_VERSION,
        "pair_id": pair_id,
        "candidate_id": candidate_id,
        "protocol_hash": protocol_hash,
        "shared": shared,
        "treatment": {"role": "treatment", "pair_id": pair_id},
        "control": {"role": "control", "pair_id": pair_id},
    }


def validate_pair_manifest(manifest: Mapping[str, Any]) -> tuple[bool, str]:
    """Return whether a pair manifest has a complete, self-consistent identity."""
    if int(manifest.get("pair_contract_version", -1)) != PAIR_CONTRACT_VERSION:
        return False, "unsupported_pair_contract_version"
    shared = manifest.get("shared")
    if not isinstance(shared, Mapping) or any(key not in shared for key in _SHARED_KEYS):
        return False, "missing_shared_identity"
    pair_id = manifest.get("pair_id")
    candidate_id = manifest.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        return False, "invalid_candidate_identity_type"
    for key in _SHARED_KEYS:
        value = shared[key]
        if key == "candidate_birth_seed":
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                return False, "invalid_shared_identity_type"
        elif key == "schema_version":
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                return False, "invalid_shared_identity_type"
        elif not isinstance(value, str) or not value:
            return False, "invalid_shared_identity_type"
    protocol_hash = manifest.get("protocol_hash")
    expected_protocol = _sha256({"contract_version": PAIR_CONTRACT_VERSION, **dict(shared)})
    expected_pair = _sha256({"candidate_id": candidate_id, "protocol_hash": expected_protocol})
    if protocol_hash != expected_protocol:
        return False, "protocol_hash_mismatch"
    if pair_id != expected_pair:
        return False, "pair_id_mismatch"
    for role in ("treatment", "control"):
        record = manifest.get(role)
        if not isinstance(record, Mapping):
            return False, f"missing_{role}_record"
        if record.get("role") != role or record.get("pair_id") != pair_id:
            return False, f"{role}_identity_mismatch"
    return True, "ok"


def shared_identity(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of the shared identity after validating the manifest."""
    valid, reason = validate_pair_manifest(manifest)
    if not valid:
        raise ValueError(f"invalid pair manifest: {reason}")
    return dict(manifest["shared"])
