"""Feature math over raw probe series.

Protocol Appendix B and section 5. Two rules govern everything here:

* The raw series are the durable record. Every feature is DERIVED, and the
  derivation must be reproducible offline from the stored series alone -- one
  of phase C's acceptance checks is that features re-derive byte-identically.
* An unmeasurable quantity is `None`, never an imputed number and never zero.
  A zero drop and an unmeasurable drop mean opposite things.
"""
from __future__ import annotations

import math
from typing import Sequence


def trailing_window(length: int) -> int:
    """The window a rung's raw drop is measured over: the last third.

    Stated once, here, because three modules used to each have their own idea
    of what "the trailing window" meant.
    """
    return max(1, int(length) // 3)


def _finite(values: Sequence[float]) -> list[float]:
    return [float(v) for v in values if v is not None and math.isfinite(float(v))]


def _median(values: Sequence[float]) -> float | None:
    finite = sorted(_finite(values))
    if not finite:
        return None
    middle = len(finite) // 2
    if len(finite) % 2:
        return finite[middle]
    return (finite[middle - 1] + finite[middle]) / 2.0


def raw_loss_drop(
    base_series: Sequence[float], grown_series: Sequence[float]
) -> float | None:
    """The ranking quantity: median(base - grown) over the trailing window.

    POSITIVE means the candidate improved. `None` means unmeasurable, and the
    ranker places it last -- it never becomes a zero.

    The two series are on IDENTICAL common-random-number batches, so any level
    shift common to both arms cancels exactly (protocol section 8.7). What the
    difference retains is the candidate's own effect.
    """
    if len(base_series) != len(grown_series):
        raise ValueError(
            "base and grown series must be step-aligned, got "
            f"{len(base_series)} and {len(grown_series)}"
        )
    if not base_series:
        return None
    window = trailing_window(len(base_series))
    deltas = [
        float(base) - float(grown)
        for base, grown in zip(base_series[-window:], grown_series[-window:])
        if base is not None
        and grown is not None
        and math.isfinite(float(base))
        and math.isfinite(float(grown))
    ]
    return _median(deltas)


def late_slope(series: Sequence[float]) -> float | None:
    """Least-squares slope over the trailing window. A recorded label only.

    Protocol section 4.4: a slope-blended composite measured WORSE than raw
    drop in replay and was abandoned. This stays a label and never becomes a
    promotion rule.
    """
    window = trailing_window(len(series))
    tail = _finite(list(series)[-window:])
    if len(tail) < 2:
        return None
    n = len(tail)
    mean_x = (n - 1) / 2.0
    mean_y = sum(tail) / n
    denominator = sum((index - mean_x) ** 2 for index in range(n))
    if denominator == 0:
        return None
    numerator = sum(
        (index - mean_x) * (value - mean_y) for index, value in enumerate(tail)
    )
    return numerator / denominator


def max_loss_spike(series: Sequence[float], *, dock_time_loss: float) -> float | None:
    """The largest excursion above the dock-time loss. Zero if never exceeded."""
    finite = _finite(series)
    if not finite:
        return None
    return max(0.0, max(finite) - float(dock_time_loss))


def steps_to_recover(
    series: Sequence[float], *, dock_time_loss: float
) -> int | None:
    """Steps until the loss first returns to its dock-time value.

    `None` means it never did within the probe -- which is a fact about the
    candidate, not a missing measurement, and the difference matters to any
    survival-style analysis downstream.
    """
    for index, value in enumerate(series):
        if value is None or not math.isfinite(float(value)):
            continue
        if float(value) <= float(dock_time_loss):
            return index
    return None


def alive_ratio(series: Sequence[float]) -> float | None:
    """Fraction of steps whose gradient RMS is finite and non-zero."""
    values = list(series)
    if not values:
        return None
    alive = sum(
        1
        for value in values
        if value is not None and math.isfinite(float(value)) and float(value) > 0.0
    )
    return alive / len(values)


def coefficient_of_variation(values: Sequence[float]) -> float | None:
    """Per-layer gradient imbalance. `None` when the mean is zero or absent."""
    finite = _finite(values)
    if len(finite) < 2:
        return None
    mean = sum(finite) / len(finite)
    if mean == 0.0:
        return None
    variance = sum((value - mean) ** 2 for value in finite) / len(finite)
    return math.sqrt(variance) / abs(mean)


def dead_layer_count(layer_series: Sequence[Sequence[float]]) -> int | None:
    """How many layers received no signal at all across the whole probe.

    Which GENE is receiving nothing is a different question from how strong
    the aggregate gradient was, and only the per-layer series can answer it
    (protocol section 5.E).
    """
    if not layer_series:
        return None
    layer_count = len(layer_series[0])
    if any(len(step) != layer_count for step in layer_series):
        raise ValueError("per-layer gradient series are ragged across steps")
    dead = 0
    for layer in range(layer_count):
        column = [step[layer] for step in layer_series]
        ratio = alive_ratio(column)
        if ratio is not None and ratio == 0.0:
            dead += 1
    return dead


def derive(
    *,
    base_loss_series: Sequence[float],
    grown_loss_series: Sequence[float],
    dock_time_loss: float,
    island_grad_rms_series: Sequence[float] = (),
    island_layer_grad_rms_series: Sequence[Sequence[float]] = (),
    gate_value_series: Sequence[float] = (),
    optimizer_relative_distance_series: Sequence[float] = (),
) -> dict[str, float | int | None]:
    """Every derived feature of one probed candidate at one horizon.

    Deliberately a flat dict of scalars: the raw series stay in the row and
    are never flattened index-by-index into a feature matrix (protocol
    section 5.H).
    """
    last_layer_step = (
        list(island_layer_grad_rms_series[-1])
        if island_layer_grad_rms_series
        else []
    )
    return {
        "loss_drop_vs_base_last_window": raw_loss_drop(
            base_loss_series, grown_loss_series
        ),
        "late_slope": late_slope(grown_loss_series),
        "max_loss_spike": max_loss_spike(
            grown_loss_series, dock_time_loss=dock_time_loss
        ),
        "steps_to_recover": steps_to_recover(
            grown_loss_series, dock_time_loss=dock_time_loss
        ),
        "island_grad_rms_median": _median(island_grad_rms_series),
        "island_grad_alive_ratio": alive_ratio(island_grad_rms_series),
        "island_layer_grad_imbalance": coefficient_of_variation(last_layer_step),
        "dead_layer_count": dead_layer_count(island_layer_grad_rms_series),
        "gate_value_final": (
            float(gate_value_series[-1]) if gate_value_series else None
        ),
        "gate_value_median": _median(gate_value_series),
        "optimizer_relative_distance_median": _median(
            optimizer_relative_distance_series
        ),
        "optimizer_relative_distance_slope": late_slope(
            optimizer_relative_distance_series
        ),
    }


def rank_by_raw_drop(
    scored: Sequence[tuple[str, float | None]],
) -> tuple[str, ...]:
    """Order candidates best-first by raw drop, unmeasurable last.

    The tie-break is the candidate's position in the generation order, which is
    a pure function of the recorded generator seed (protocol section 16.1).
    `scored` must therefore arrive in generation order, and the sort is stable,
    so equal drops keep it.
    """
    order = {candidate: index for index, (candidate, _) in enumerate(scored)}
    measurable = [(cid, drop) for cid, drop in scored if drop is not None]
    unmeasurable = [cid for cid, drop in scored if drop is None]
    measurable.sort(key=lambda item: (-float(item[1]), order[item[0]]))
    unmeasurable.sort(key=lambda cid: order[cid])
    return tuple(cid for cid, _ in measurable) + tuple(unmeasurable)
