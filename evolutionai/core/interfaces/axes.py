"""Model axis contracts (Layer 0; plan §3.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch.nn as nn
from torch import Tensor


class AttentionAxis(nn.Module, ABC):
    """Attention axis contract (plan §3.1)."""

    def __init__(self, dim: int, n_heads: int, head_dim: int, *, qk_norm: bool = False) -> None:
        raise NotImplementedError

    @abstractmethod
    def forward(self, x: Tensor, position: PositionEncoding) -> Tensor:
        raise NotImplementedError

    @property
    @abstractmethod
    def is_fast_path(self) -> bool:
        raise NotImplementedError


class FFNAxis(nn.Module, ABC):
    """Feed-forward axis contract (plan §3.1)."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        raise NotImplementedError

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError


class NormStrategy(nn.Module, ABC):
    """Normalisation placement contract (plan §3.1)."""

    @abstractmethod
    def forward(self, x: Tensor, position: PositionEncoding) -> Tensor:
        raise NotImplementedError


class CrossConnection(nn.Module, ABC):
    """Cross-layer connection contract (plan §3.1).

    CONTRACT: concrete initialisation MUST be the identity (zero
    contribution from prior layers) so that inserting a cross-connection
    is function-preserving at step 0.
    """

    kuark_kind: str

    @abstractmethod
    def forward(self, x: Tensor, prior: Sequence[Tensor]) -> Tensor:
        raise NotImplementedError


class PositionEncoding(nn.Module, ABC):
    """Positional encoding contract (plan §3.1)."""

    @abstractmethod
    def encode(self, x: Tensor, offset: int = 0) -> Tensor:
        raise NotImplementedError
