"""Signal-derived topology candidate helpers."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt


@dataclass(frozen=True)
class SignalSnapshot:
    per_layer_entropy: dict[int, float]
    per_layer_grad_norm: dict[int, float]
    per_layer_saturation: dict[int, float]
    val_loss: float = float("nan")
    train_loss: float = float("nan")
    step: int = 0


def topology_target_candidates(
    snapshot: SignalSnapshot | None,
    *,
    top_k: int = 4,
    min_layer: int = 1,
) -> list[int]:
    if snapshot is None:
        return []
    layers = sorted(
        set(snapshot.per_layer_saturation) | set(snapshot.per_layer_grad_norm)
    )
    layers = [i for i in layers if i >= min_layer]
    sat_z = _zmap(snapshot.per_layer_saturation)
    grad_z = _zmap(snapshot.per_layer_grad_norm)
    scored = [
        (0.6 * sat_z.get(i, 0.0) + 0.4 * grad_z.get(i, 0.0), i)
        for i in layers
    ]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [i for _, i in scored[:max(0, int(top_k))]]


def topology_source_candidates(
    snapshot: SignalSnapshot | None,
    target_layer: int,
    *,
    top_k: int = 3,
    min_distance: int = 1,
) -> list[int]:
    if snapshot is None:
        return []
    candidates = [
        i for i in snapshot.per_layer_entropy
        if i < target_layer and (target_layer - i) >= min_distance
    ]
    if not candidates:
        return []
    entropy_z = _zmap(snapshot.per_layer_entropy)
    max_dist = max(1, target_layer)
    scored = [
        (0.7 * entropy_z.get(i, 0.0) - 0.3 * ((target_layer - i) / max_dist), i)
        for i in candidates
    ]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [i for _, i in scored[:max(0, int(top_k))]]


def select_multi_skip_depths(
    snapshot: SignalSnapshot | None,
    target_layer: int,
    *,
    k: int = 3,
    fallback: tuple[int, ...] = (1, 2, 3),
) -> tuple[int, ...]:
    sources = topology_source_candidates(snapshot, target_layer, top_k=k)
    if not sources:
        return fallback[:k]
    depths = tuple(max(1, int(target_layer) - int(src)) for src in sources)
    return depths or fallback[:k]


def _zmap(values: dict[int, float]) -> dict[int, float]:
    clean = {k: float(v) for k, v in values.items() if v == v}
    if not clean:
        return {}
    vals = list(clean.values())
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / max(1, len(vals))
    sd = sqrt(var) if var > 0 else 1.0
    return {k: (v - mu) / sd for k, v in clean.items()}
