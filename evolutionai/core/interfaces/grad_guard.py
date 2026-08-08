"""Gradient NaN-isolation guard abstract base class (plan §3.6, ref §4.2).

The contract is exercised via ``clip``: the train loop calls
``clip(params, max_norm)`` immediately before ``optimizer.step``. When
any parameter gradient is non-finite, ``clip`` zeroes the entire
gradient vector so the optimiser applies a finite step; otherwise it
returns the post-clip total norm. ``check_forward`` is a pure tensor
predicate used by integration strategies to trigger candidate
apoptosis on non-finite activations. ``attach`` is retained for
compatibility so wiring can record which networks are tracked by the
guard.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch.nn as nn
    from torch import Tensor


class GradGuard(ABC):
    """NaN-isolation shield driven by ``clip`` (plan §3.6, invariant #4).

    ``clip`` is the canonical pre-step guard: the train loop calls
    ``clip(params, max_norm)`` immediately before ``optimizer.step``
    and ``clip`` zeroes the entire gradient vector on any non-finite
    input so the optimiser applies a finite step. ``check_forward``
    is a pure tensor predicate used by integration strategies to
    trigger candidate apoptosis on non-finite activations. ``attach``
    is retained for compatibility so wiring can record which networks
    are tracked by the guard.
    """

    @abstractmethod
    def attach(self, module: nn.Module) -> None:
        raise NotImplementedError("GradGuard.attach is a contract stub")

    @abstractmethod
    def check_forward(self, x: Tensor) -> bool:
        raise NotImplementedError("GradGuard.check_forward is a contract stub")

    @abstractmethod
    def clip(self, params: Iterable[Tensor], max_norm: float) -> float:
        raise NotImplementedError("GradGuard.clip is a contract stub")
