"""Block: composes the four block-local axes (position, attention, ffn, norm).

The cross-block connection is owned by ``MindNetwork.cross_connections``
(plan section A.7 B4: single channel, no duplication inside Block).
``Block.cross`` is still constructed (callers pass ``cross=`` and the
attribute is queried by ``_tag_axis_kinds`` / tests) but Block.forward no
longer applies it -- the network-level cross_connections[i] is the single
channel.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from evolutionai.core.interfaces.axes import (
    AttentionAxis,
    CrossConnection,
    FFNAxis,
    NormStrategy,
    PositionEncoding,
)
from evolutionai.model.registry import AxisRegistry

__all__ = ["Block"]


class Block(nn.Module):
    """Four-axis transformer block composition (no cross; see class docstring).

    Construction accepts axis kinds as strings; the strings are resolved
    through the supplied (or default) ``AxisRegistry`` so the composition
    root can swap implementations without modifying this module.

    The forward path is::

        x = x + attention(norm(x, position), position)
        x = x + ffn(norm(x, position))
    """

    def __init__(
        self,
        *,
        dim: int,
        n_heads: int,
        head_dim: int,
        position: str,
        attention: str,
        ffn: str,
        norm: str,
        cross: str,
        registry: AxisRegistry | None = None,
        hidden_dim: int | None = None,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        if hidden_dim is None:
            hidden_dim = 4 * self.dim
        self.hidden_dim = int(hidden_dim)
        self.qk_norm = bool(qk_norm)
        self._registry = registry if registry is not None else AxisRegistry.default()

        self.position: PositionEncoding = self._registry.build_position(
            position, dim=self.dim, n_heads=self.n_heads, head_dim=self.head_dim
        )
        # Every registered attention kind accepts a ``qk_norm`` kwarg
        # (BaseAttention subclasses inherit it; mamba/mamba2/differential
        # declare it explicitly), so forwarding it here is uniform across
        # the axis family. Per-head Q/K RMSNorm is a proven stabiliser
        # (archive A/B winner) but stays OFF unless the composition root
        # opts in via config.
        self.attention: AttentionAxis = self._registry.build_attention(
            attention, dim=self.dim, n_heads=self.n_heads, head_dim=self.head_dim,
            qk_norm=self.qk_norm,
        )
        self.ffn: FFNAxis = self._registry.build_ffn(ffn, dim=self.dim, hidden_dim=self.hidden_dim)
        self.norm: NormStrategy = self._registry.build_norm(norm, dim=self.dim)
        # Block.cross is kept (attribute + parameter) for callers that
        # introspect the axis tree; the forward path is now single
        # channel via MindNetwork.cross_connections (plan section A.7 B4).
        self.cross: CrossConnection = self._registry.build_cross(cross, dim=self.dim)

    def forward(self, x: Tensor) -> Tensor:
        h = self.attention(self.norm(x, self.position), self.position)
        x = x + h
        return x + self.ffn(self.norm(x, self.position))
