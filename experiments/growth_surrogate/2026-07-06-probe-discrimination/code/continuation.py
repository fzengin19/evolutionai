"""Outcome-blind selection of safe N1000 rows for N3000 continuation."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable


CONTINUATION_HORIZON = 3_000
_STRATUM_ORDER = ("finite_tail", "top_finite", "bottom_finite", "random_finite")


@dataclass(frozen=True)
class ContinuationSelection:
    candidate_id: str
    horizon: int
    stratum: str
    inclusion_probability: float
    source_horizon: int


def _quality(row: dict[str, Any]) -> float | None:
    features = row.get("features")
    if not isinstance(features, dict):
        return None
    value = features.get("loss_drop_vs_base_last_window")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _eligible(rows: Iterable[dict[str, Any]]) -> list[tuple[str, float, dict[str, Any]]]:
    out: list[tuple[str, float, dict[str, Any]]] = []
    seen: set[str] = set()
    for row in rows:
        if int(row.get("N", -1)) != 1_000:
            continue
        if bool(row.get("objective_broken")):
            continue
        probe = row.get("probe")
        if isinstance(probe, dict) and probe.get("probe_status") not in {
            None, "completed", "continued"
        }:
            continue
        candidate_id = str(row.get("candidate_id", ""))
        value = _quality(row)
        if not candidate_id or candidate_id in seen or value is None:
            continue
        seen.add(candidate_id)
        out.append((candidate_id, value, row))
    return sorted(out, key=lambda item: item[0])


def _hash_order(items: list[tuple[str, float, dict[str, Any]]], seed: int):
    return sorted(
        items,
        key=lambda item: hashlib.sha256(
            f"{int(seed)}:{item[0]}".encode("utf-8")
        ).hexdigest(),
    )


def _partition(
    eligible: list[tuple[str, float, dict[str, Any]]], seed: int
) -> dict[str, list[tuple[str, float, dict[str, Any]]]]:
    tail = sorted((item for item in eligible if item[1] <= 0.0), key=lambda item: (item[1], item[0]))
    positive = sorted((item for item in eligible if item[1] > 0.0), key=lambda item: (-item[1], item[0]))
    if not positive:
        return {"finite_tail": tail, "top_finite": [], "bottom_finite": [], "random_finite": []}
    band = max(1, math.ceil(len(positive) / 4))
    top = positive[:band]
    bottom_start = max(band, len(positive) - band)
    bottom = positive[bottom_start:]
    middle = positive[band:bottom_start]
    return {
        "finite_tail": tail,
        "top_finite": top,
        "bottom_finite": bottom,
        "random_finite": _hash_order(middle, seed),
    }


def _quotas(partitions: dict[str, list], target: int) -> dict[str, int]:
    available = [name for name in _STRATUM_ORDER if partitions[name]]
    if not available:
        return {name: 0 for name in _STRATUM_ORDER}
    quotas = {name: 0 for name in _STRATUM_ORDER}
    remaining = int(target)
    # Round-robin is fixed and deterministic. It also handles a small campaign
    # without silently discarding a non-empty stratum.
    while remaining > 0:
        progressed = False
        for name in available:
            if quotas[name] < len(partitions[name]):
                quotas[name] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    return quotas


def select_continuation_cohort(
    rows: Iterable[dict[str, Any]], *, fraction: float, seed: int
) -> list[ContinuationSelection]:
    """Select a frozen, outcome-blind cohort from safe N1000 observations.

    ``fraction`` is a protocol parameter, not a stopping target. The function
    reads only N1000 safety/telemetry fields and never inspects post-integration
    outcomes.
    """
    fraction = float(fraction)
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    eligible = _eligible(rows)
    target = min(len(eligible), max(1, math.ceil(len(eligible) * fraction))) if eligible else 0
    partitions = _partition(eligible, int(seed))
    quotas = _quotas(partitions, target)
    selected: list[ContinuationSelection] = []
    for stratum in _STRATUM_ORDER:
        members = partitions[stratum]
        quota = quotas[stratum]
        if quota <= 0:
            continue
        if stratum == "top_finite":
            chosen = members[:quota]
        elif stratum in {"bottom_finite", "finite_tail"}:
            chosen = members[:quota]
        else:
            chosen = _hash_order(members, int(seed))[:quota]
        probability = min(1.0, float(quota) / float(len(members)))
        selected.extend(
            ContinuationSelection(
                candidate_id=item[0], horizon=CONTINUATION_HORIZON,
                stratum=stratum, inclusion_probability=probability,
                source_horizon=1_000,
            )
            for item in chosen
        )
    return sorted(selected, key=lambda item: item.candidate_id)
