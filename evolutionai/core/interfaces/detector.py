"""Plateau detector abstract base class (plan §3.5)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from evolutionai.core.types import FireDecision, ProgressSnapshot


class PlateauDetector(ABC):
    """Contract for the plateau detector.

    Inspects the progress history and decides whether to fire a
    tournament (``FIRE``), keep waiting (``WAIT``), or abort (``ABORT``).
    A swappable policy: concrete detectors live in higher layers
    (plan §3.5).
    """

    @abstractmethod
    def decide(self, history: list[ProgressSnapshot]) -> FireDecision:
        raise NotImplementedError(
            "PlateauDetector.decide is a contract; impls live in higher layers."
        )
