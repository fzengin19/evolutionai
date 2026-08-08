"""Integration strategy contract (Layer 0; plan §3.4)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.optim import Optimizer

    from evolutionai.core.interfaces.model import Network
    from evolutionai.core.types.descriptors import MutationHandle
    from evolutionai.core.types.records import IntegrationReport


class IntegrationStrategy(ABC):
    """Integration strategy contract (plan §3.4).

    Swappable policy for steering a freshly mutated network through its
    raw phase without damaging the base. Taking the abstract ``TrainLoop``
    as a parameter is legitimate pure DI: the binding is to the ABC in
    ``core.interfaces``, never to the concrete ``training.loop.TrainLoop``.
    """

    @abstractmethod
    def integrate(
        self,
        net: Network,
        handle: MutationHandle,
        optimizer: Optimizer,
        trainer: TrainLoop,
        baseline_loss: float,
        *,
        max_steps: int,
    ) -> IntegrationReport:
        raise NotImplementedError
