"""Mutable network contract (Layer 0; plan §3.2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch.nn as nn
from torch import Tensor

if TYPE_CHECKING:
    from evolutionai.core.types.records import ArchitectureRecord


class Network(nn.Module, ABC):
    """Mutable network contract (plan §3.2).

    The load-bearing members ``transitions``, ``cross_connections``,
    and ``final_transition`` are first-class on the ABC so that any
    concrete implementation can reproduce the legacy model's
    mixed-dim bridging behaviour.

    Subclasses also expose the protected bookkeeping tuples
    ``_per_block_kinds``, ``_per_cross_kinds``, and the refresh hook
    ``_tag_axis_kinds``. Mutation operators (plan §3.3) read these
    to keep axis-kind strings in lockstep with the structural lists;
    declaring them here removes 48 ``# type: ignore[attr-defined]``
    sites across the operator layer (plan §3.9 lint hygiene).
    """

    blocks: nn.ModuleList
    cross_connections: nn.ModuleList
    transitions: nn.ModuleList
    final_transition: nn.Module
    _per_block_kinds: tuple[tuple[str, str, str, str, str], ...]
    _per_cross_kinds: tuple[str, ...]

    @abstractmethod
    def _tag_axis_kinds(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def forward(
        self, tokens: Tensor, targets: Tensor | None = None, return_hidden: bool = False
    ) -> Tensor:
        raise NotImplementedError

    @abstractmethod
    def forward_up_to_layer(self, tokens: Tensor, up_to_idx: int) -> Tensor:
        raise NotImplementedError

    @abstractmethod
    def step_ramp(self, ramp_steps: int) -> None:
        raise NotImplementedError

    @abstractmethod
    def realign_transitions(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def architecture_record(self) -> ArchitectureRecord:
        raise NotImplementedError

    @property
    @abstractmethod
    def num_params(self) -> int:
        raise NotImplementedError
