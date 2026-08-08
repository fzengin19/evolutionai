"""Raw-drop ranker for the tournament.

Cost-normalised ranking (``composite_scores()``) is explicitly
rejected by project rule (ODAK / SPEC): the ranker uses ONLY the
raw drop ``loss_drop_vs_base_last_window``. A negative raw drop
means the grown net's last-window loss is BELOW the frozen base's
loss by ``|drop|`` -- the candidate IMPROVED the base, which is
what we want.

This module is small on purpose:

  * ``raw_drop(...)`` derives the drop from a probe ``tel`` dict
    (median over the last third of the grown-loss series vs the
    constant frozen-base series). Matches ``metrics._last_window_median``
    semantics but is pure -- no evolutionai import.
  * ``rank_by_raw_drop(records)`` orders candidate records by
    ``loss_drop_vs_base_last_window`` descending. The records are
    plain dicts the caller builds (the tournament's ``run()`` keeps
    the ranker free of evolutionai-side state).

The ranker is deliberately NOT cost-normalised and NOT shaped by
the ``composite_scores()`` heuristic the offline data factory
uses -- both are deliberately kept separate so the tournament
can be re-tuned without re-touching the data-factory lane.
"""
from __future__ import annotations

import math
from typing import Iterable

from statistics import median


def _finite(xs) -> list[float]:
    """Only genuinely finite scalars survive (None / NaN / Inf dropped)."""
    out: list[float] = []
    for x in xs or []:
        if x is None:
            continue
        try:
            f = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def _last_window_median(
    xs: list[float], trailing_window: int | None = None
) -> float | None:
    xs = _finite(xs)
    if len(xs) < 1:
        return None
    w = (
        max(1, int(trailing_window))
        if trailing_window is not None
        else max(1, len(xs) // 3)
    )
    return float(median(xs[-w:]))


def raw_drop(tel: dict, trailing_window: int | None = None) -> float | None:
    """Raw drop ``base - grown`` over the last window of the CRN series.

    Returns ``None`` when the series is too short or the baseline
    is missing (the ranker treats a null drop as "unmeasurable,
    not a zero" -- a missing field is a construction failure).
    """
    raw_grown = tel.get("crn_grown_loss_series")
    raw_base = tel.get("crn_base_loss_series")
    grown = _finite(raw_grown)
    base = _finite(raw_base)
    if not base:
        return None
    if not grown:
        return None
    # A frozen-base series is normally constant, but pairwise alignment
    # keeps the metric correct for a corpus/evaluator that reports a
    # separate baseline value per batch.
    if len(base) == 1:
        aligned_base = [base[0]] * len(grown)
    elif len(base) == len(grown):
        aligned_base = base
    else:
        aligned_base = [base[-1]] * len(grown)
    window = (
        max(1, int(trailing_window))
        if trailing_window is not None
        else max(1, len(grown) // 3)
    )
    differences = [
        b - g for b, g in zip(aligned_base[-window:], grown[-window:], strict=False)
    ]
    if not differences:
        return None
    return float(median(differences))


def rank_by_raw_drop(records: Iterable[dict]) -> list[dict]:
    """Rank ``records`` by ``loss_drop_vs_base_last_window`` descending.

    The function does NOT mutate the input records -- it returns
    a fresh list ordered from highest drop to lowest. ``None``
    drops are sorted to the END (never the front); ties are broken
    by the original order so the ranking is stable.
    """
    ordered = list(records)
    def key(r: dict):
        drop = r.get("loss_drop_vs_base_last_window")
        # ``None`` -> -inf so it sorts to the end; finite floats are
        # ranked descending via negation. The index tiebreak keeps
        # the original order on ties.
        try:
            value = float(drop)
        except (TypeError, ValueError):
            value = float("-inf")
        if not math.isfinite(value):
            value = float("-inf")
        return (-value, 0)
    indexed = list(enumerate(ordered))
    indexed.sort(key=lambda pair: (key(pair[1])[0], pair[0]))
    return [r for _, r in indexed]


__all__ = ["raw_drop", "rank_by_raw_drop"]
