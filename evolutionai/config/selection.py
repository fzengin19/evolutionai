"""Tournament gate thresholds (Layer 1; plan §3.8)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SelectionConfig:
    """Tournament gate thresholds (Layer 1)."""

    material_gain_threshold: float = 0.0  # loss delta to beat baseline
    paired_ci_alpha: float = 0.05
    pareto_min_metrics: int = 3
    min_probe_steps: int = 100
