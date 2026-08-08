"""Two-stage pre-screening (Layer 1; plan §3.8)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TriageConfig:
    """Two-stage pre-screening (Layer 1)."""

    stage1_steps: int = 30
    stage2_steps: int = 100
    stage1_keep_ratio: float = 0.5
    stage2_keep_count: int = 4
