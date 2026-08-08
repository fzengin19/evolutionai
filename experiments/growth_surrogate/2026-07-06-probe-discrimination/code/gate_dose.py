"""Pure contracts for the isolated gate-dose pilot.

This module deliberately owns no model construction and no training loop.  It
only defines the three pre-registered gate policies, deterministic candidate
membership, and the audit manifest used by the pilot runner.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math


@dataclass(frozen=True)
class GateDosePolicy:
    """One fixed gate policy for a pilot arm."""

    policy_id: str
    gate_value: float | None

    def __post_init__(self) -> None:
        if not self.policy_id:
            raise ValueError("policy_id must be non-empty")
        if self.gate_value is not None:
            value = float(self.gate_value)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("gate_value must be a finite number in [0, 1]")


PILOT_POLICIES: tuple[GateDosePolicy, ...] = (
    GateDosePolicy("current", None),
    GateDosePolicy("gate_0p10", 0.10),
    GateDosePolicy("gate_0p20", 0.20),
)

PRIMARY_HORIZONS: tuple[int, ...] = (50, 400)
EXTENSION_HORIZONS: tuple[int, ...] = (1000,)


def parse_pilot_horizons(raw: str) -> tuple[int, ...]:
    """Accept the original pilot or the isolated N1000 extension only."""
    values = tuple(int(part.strip()) for part in str(raw).split(",") if part.strip())
    if values not in (PRIMARY_HORIZONS, EXTENSION_HORIZONS):
        raise ValueError(
            f"pilot horizons must be {PRIMARY_HORIZONS} or {EXTENSION_HORIZONS}; "
            f"got {values}"
        )
    return values


def policy_by_id(policy_id: str) -> GateDosePolicy:
    for policy in PILOT_POLICIES:
        if policy.policy_id == policy_id:
            return policy
    raise KeyError(f"unknown gate-dose policy: {policy_id}")


def parse_policy_ids(raw: str) -> tuple[GateDosePolicy, ...]:
    """Resolve a pre-registered comma-separated policy subset.

    The default pilot still uses all three arms. A fresh confirmation cohort may
    explicitly select only ``current`` so its long-horizon label measures the
    production policy without spending three times the GPU budget.
    """
    ids = tuple(part.strip() for part in str(raw).split(",") if part.strip())
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("policy list must contain unique non-empty ids")
    try:
        policies = tuple(policy_by_id(policy_id) for policy_id in ids)
    except KeyError as exc:
        raise ValueError(f"unknown gate-dose policy: {exc.args[0]}") from exc
    return policies


def apply_gate_policy(net, policy: GateDosePolicy) -> float | None:
    """Apply a policy to the live learnable gate and return its value.

    ``None`` is the current production behavior and intentionally leaves the
    freshly docked gate untouched.  Non-current arms use the same learnable
    parameter and optimizer path; only its initial scalar is overridden.
    """
    if policy.gate_value is None:
        return None
    blocks = getattr(net, "blocks", None)
    if not blocks:
        raise ValueError("network has no blocks")
    block = blocks[-1]
    setter = getattr(block, "set_mask", None)
    getter = getattr(block, "gate_raw_value", None)
    if not callable(setter) or not callable(getter):
        raise TypeError("pilot requires a live learnable gate with set_mask/gate_raw_value")
    setter(float(policy.gate_value))
    observed = float(getter())
    if not math.isfinite(observed) or abs(observed - float(policy.gate_value)) > 1e-6:
        raise RuntimeError(
            f"gate override did not stick: requested={policy.gate_value} observed={observed}"
        )
    return observed


def choose_fixed_candidates(candidates, *, count: int, seed: int) -> list[str]:
    """Choose outcome-blind candidate ids using a stable hash, not list order."""
    if int(count) <= 0:
        raise ValueError("count must be > 0")
    rows = []
    for candidate in candidates:
        candidate_id = str(getattr(candidate, "candidate_id", ""))
        if not candidate_id:
            raise ValueError("candidate is missing candidate_id")
        key = hashlib.sha256(f"{int(seed)}:{candidate_id}".encode()).hexdigest()
        rows.append((key, candidate_id))
    rows.sort()
    selected = [candidate_id for _key, candidate_id in rows[: int(count)]]
    if len(selected) != int(count):
        raise ValueError(f"only {len(selected)} candidates available; need {count}")
    return selected


def policy_manifest(*, pilot_id: str, seed: int, candidate_ids: list[str],
                    horizons: tuple[int, ...],
                    policies: tuple[GateDosePolicy, ...] = PILOT_POLICIES) -> dict:
    """Build the immutable pilot manifest before any probe outcome exists."""
    if not pilot_id:
        raise ValueError("pilot_id must be non-empty")
    ids = [str(value) for value in candidate_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("candidate_ids must be unique")
    ns = [int(value) for value in horizons]
    if not ns or any(value <= 0 for value in ns):
        raise ValueError("horizons must contain positive integers")
    membership_sha = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    return {
        "pilot_id": pilot_id,
        "seed": int(seed),
        "candidate_ids": ids,
        "candidate_manifest_sha256": membership_sha,
        "horizons": ns,
        "policies": [asdict(policy) for policy in policies],
        "selection": "stable_sha256_before_outcomes",
        "main_dataset_mutated": False,
    }
