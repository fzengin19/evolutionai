"""Telemetry and progress sink abstract base classes (plan §3.6)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from evolutionai.core.types import ProgressSnapshot


class TelemetrySink(ABC):
    """Structured event sink for telemetry (plan §3.6)."""

    @abstractmethod
    def emit(self, event: dict) -> None:
        raise NotImplementedError("TelemetrySink.emit is a contract stub")


class ProgressSink(ABC):
    """Progress snapshot sink driving the status strip (plan §3.6)."""

    @abstractmethod
    def emit(self, snapshot: ProgressSnapshot) -> None:
        raise NotImplementedError("ProgressSink.emit is a contract stub")
