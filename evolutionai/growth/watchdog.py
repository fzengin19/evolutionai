"""Watchdog — long-running health monitor for the main training loop.

Pure-composition orchestrator (NO ABC per plan section 3.8).
"""

from __future__ import annotations


class Watchdog:
    """Watches training and triggers apoptosis/integration when thresholds trip."""

    def __init__(self) -> None:
        raise NotImplementedError("Watchdog is a Phase 0 stub")

    def tick(self, *args: object, **kwargs: object) -> None:
        """Sample current health and emit a verdict if action is needed."""
        raise NotImplementedError("Watchdog.tick is a Phase 0 stub")
