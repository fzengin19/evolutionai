"""Statistical record types for selection and scoring."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PairedStats:
    """Paired bootstrap / permutation statistics (plan §3.6 selection)."""

    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_samples: int


@dataclass(frozen=True)
class MaterialGains:
    """Material resource deltas of a mutation (for WinnerGate material check)."""

    param_delta: int
    flops_delta: float
    memory_delta_mb: float
