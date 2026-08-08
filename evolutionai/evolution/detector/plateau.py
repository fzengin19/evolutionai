"""Plateau detector (EMA slope on val_loss history).

Phase 0 contract-only stub. Concrete behaviour is introduced in plan section 4.
"""

from __future__ import annotations


class PlateauDetector:
    """Decides whether to FIRE a tournament based on plateau signal."""

    def __init__(self) -> None:
        raise NotImplementedError("PlateauDetector is a Phase 0 stub")
