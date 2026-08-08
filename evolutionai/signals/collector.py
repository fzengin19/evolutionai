"""SignalCollector: gathers per-block signals during a forward pass."""

from __future__ import annotations

from typing import Any


class SignalCollector:
    """Collect per-block signals (e.g. activation norms, gradient norms)."""

    def __init__(self) -> None:
        raise NotImplementedError("SignalCollector is a Phase 0 stub")

    def collect(self, *args: object, **kwargs: object) -> Any:
        """Run a forward pass and return a list of ``SignalSnapshot``."""
        raise NotImplementedError("SignalCollector.collect is a Phase 0 stub")
