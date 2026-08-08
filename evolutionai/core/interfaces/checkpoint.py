"""Atomic checkpoint store abstract base class (plan §3.6)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from torch.optim import Optimizer


class CheckpointStore(ABC):
    """Atomic checkpoint save/load with architecture rebuild (plan §3.6).

    ``save`` writes via temp-file -> fsync -> atomic rename so a crash mid-write
    never leaves a partial file (invariant #5). ``load`` rebuilds the
    architecture record from file metadata, reconstructs the network, then
    loads the state dict (architecture record round-trip, invariant #6).
    """

    @abstractmethod
    def save(
        self,
        path: Path,
        net: Network,
        optim: Optimizer,
        scaler: Any,
        step: int,
        extra: dict,
    ) -> Path:
        raise NotImplementedError("CheckpointStore.save is a contract stub")

    @abstractmethod
    def load(
        self,
        path: Path,
        net: Network,
        optim: Optimizer | None = None,
        scaler: Any = None,
    ) -> dict:
        raise NotImplementedError("CheckpointStore.load is a contract stub")
