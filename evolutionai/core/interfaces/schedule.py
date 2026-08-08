"""Learning-rate schedule abstract base class (plan §3.6)."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LRSchedule(ABC):
    """Per-step learning-rate contract with multi-group scaling (plan §3.6).

    ``lr_at`` returns the base learning rate for a step. ``group_scale``
    returns a per-group multiplier: ``"old"`` parameters stay at 1.0 (stable
    base), ``"new"`` parameters ramp from 0 to 1 (asymmetric-optim /
    frozen-warmup). With a single param group both methods return 1.0.
    """

    @abstractmethod
    def lr_at(self, step: int) -> float:
        raise NotImplementedError("LRSchedule.lr_at is a contract stub")

    @abstractmethod
    def group_scale(self, group_tag: str, step: int) -> float:
        raise NotImplementedError("LRSchedule.group_scale is a contract stub")
