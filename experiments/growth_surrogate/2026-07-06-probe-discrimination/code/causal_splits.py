"""Deterministic, outcome-blind candidate split assignment.

The split is a property of candidate identity and a frozen salt.  It never
reads a probe, promotion, or post-integration outcome, so the assignment can be
written before collection and reused at every scale without leakage.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


SPLIT_CONTRACT_VERSION = 1
SPLIT_SALT = "growth-predictor-causal-split-20260717"
SPLITS = ("train", "calibration", "holdout")
FRACTIONS = {"train": 0.70, "calibration": 0.15, "holdout": 0.15}


def _bucket(candidate_id: str) -> int:
    digest = hashlib.sha256(
        f"{SPLIT_SALT}:{str(candidate_id)}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") % 10_000


def split_for_candidate(candidate_id: str) -> str:
    bucket = _bucket(candidate_id)
    if bucket < 7_000:
        return "train"
    if bucket < 8_500:
        return "calibration"
    return "holdout"


def split_manifest_payload() -> dict[str, Any]:
    return {
        "split_contract_version": SPLIT_CONTRACT_VERSION,
        "salt": SPLIT_SALT,
        "splits": list(SPLITS),
        "fractions": dict(FRACTIONS),
        "assignment": "sha256(salt:candidate_id)[:8] mod 10000",
    }


def split_manifest_hash() -> str:
    raw = json.dumps(
        split_manifest_payload(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_split_name(value: str) -> bool:
    return str(value) in SPLITS
