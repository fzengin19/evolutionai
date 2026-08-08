"""Mutation operator contracts (Layer 0; plan §3.3)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch.nn as nn

    from evolutionai.core.interfaces.model import Network
    from evolutionai.core.types.descriptors import (
        MutationDescriptor,
        MutationHandle,
        MutationKind,
    )


class InitStrategy(ABC):
    """Function-preserving weight initialisation contract (plan §3.3)."""

    @abstractmethod
    def init(self, new_module: nn.Module, *, context: InitContext) -> None:
        raise NotImplementedError


class MutationOperator(ABC):
    """Stateless mutation operator contract (plan §3.3).

    Operators produce/apply typed descriptors; all state lives in the
    descriptor (frozen) and the handle (mutable). This replaces legacy
    string dispatch (``"depth_add:3"``) with value-objects.
    """

    kind: MutationKind

    @abstractmethod
    def enumerate(self, net: Network) -> list[MutationDescriptor]:
        raise NotImplementedError

    @abstractmethod
    def apply(self, net: Network, desc: MutationDescriptor, init: InitStrategy) -> MutationHandle:
        raise NotImplementedError

    @abstractmethod
    def absorb(self, net: Network, handle: MutationHandle) -> None:
        """Commit a mutation handle into the network (plan §3.3 absorb contract).

        Dispatches on ``handle.op``:
        - depth_add (mixed-dim): split the wrapped Sequential into
          T_in / block / T_out, then wire transitions and final_transition.
        - depth_remove: delete the slot from blocks, transitions, and
          cross_connections.
        - duplicate: reduce to a depth_add.
        - topology: replace cross_connections[idx].

        Every absorb call MUST be followed by ``net.realign_transitions()``.
        A DeepNorm norm_kind with a depth change raises BEFORE mutation
        (the guard fires while the model is still clean).
        """
        raise NotImplementedError

    @abstractmethod
    def cost_estimate(self, net: Network, desc: MutationDescriptor) -> float:
        raise NotImplementedError
