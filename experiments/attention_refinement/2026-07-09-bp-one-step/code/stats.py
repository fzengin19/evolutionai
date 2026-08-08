"""Pure paired-difference statistics (numpy only; no torch, no evolutionai).

Percentile paired bootstrap over per-seed deltas, matching the semantics of
``experiments/ab_harness/statistics.paired_bootstrap_ci`` (NO BCa). Re-implemented
locally so this ablation stays fully self-contained under ``experiments/`` and does
not drag in the ab_harness package __init__ (which imports the evolutionai runtime).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class PairedResult(NamedTuple):
    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n: int
    excludes_zero: bool


def paired_bootstrap(deltas, *, n_resamples: int = 5000, alpha: float = 0.05,
                     seed: int = 0) -> PairedResult:
    """Percentile bootstrap CI + two-sided p-value for paired deltas.

    ``deltas[i]`` is (arm - control) on shared seed i. A positive mean_delta with a
    CI that excludes 0 means the arm beats the control paired-significantly.
    """
    arr = np.asarray(list(deltas), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return PairedResult(float("nan"), float("nan"), float("nan"), 1.0, 0, False)
    if n == 1:
        # One paired seed is a point observation, not evidence of significance. Return
        # the observed mean for diagnostics but never let it trigger a verdict.
        return PairedResult(float(arr.mean()), float("nan"), float("nan"), 1.0, 1, False)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    # Two-sided bootstrap p-value: fraction of resamples on the opposite side of 0,
    # doubled and clamped. Centered convention.
    frac_le0 = float(np.mean(boot_means <= 0.0))
    frac_ge0 = float(np.mean(boot_means >= 0.0))
    p = min(1.0, 2.0 * min(frac_le0, frac_ge0))
    excludes = (lo > 0.0) or (hi < 0.0)
    return PairedResult(float(arr.mean()), lo, hi, p, n, bool(excludes))
