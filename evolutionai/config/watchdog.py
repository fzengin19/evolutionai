"""Post-commit validation monitor (Layer 1; plan §3.8)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class WatchdogConfig:
    """Post-commit val monitor (Layer 1)."""

    val_steps_after_commit: int = 200
    rollback_threshold: float = 0.02  # 2% loss regression -> rollback
