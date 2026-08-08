"""Optimizer factory and optimizer state-transfer abstract base classes (plan §3.6)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.optim import Optimizer

    from evolutionai.core.types import MutationHandle


class OptimizerFactory(ABC):
    """Builds an optimizer for a network, optionally splitting param groups.

    When ``new_params`` is provided the factory creates asymmetric groups
    (frozen-warmup / asymmetric-optim) so newly added parameters can be ramped
    independently of the stable base (plan §3.6, §3.4).
    """

    @abstractmethod
    def build(
        self,
        net: Network,
        lr: float,
        *,
        new_params: set | None = None,
        weight_decay: float = 0.0,
    ) -> Optimizer:
        raise NotImplementedError("OptimizerFactory.build is a contract stub")


class OptimizerStateTransfer(ABC):
    """Transfer optimizer momentum/variance across a mutation (plan §3.6).

    Strategies: copy-momentum (duplicate: old layer m/v cloned to the new),
    zero-warmup (depth_add: new layer starts fresh), width-remap (width grow:
    old neuron m/v preserved, new neurons initialized to zero). Prevents the
    post-mutation optimizer step from diverging (invariant #7).
    """

    @abstractmethod
    def transfer(self, optim: Optimizer, net: Network, handle: MutationHandle) -> None:
        raise NotImplementedError("OptimizerStateTransfer.transfer is a contract stub")
