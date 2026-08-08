"""No-position-encoding axis (plan section 1, position axis).

Adds no positional information; ``encode`` is the identity. Competitive in
some small-model regimes (Haviv et al. 2022; Kazemnejad et al. 2023).
"""

from __future__ import annotations

from torch import Tensor

from evolutionai.model.axes.position.base import PositionAxis


class NoPEPosition(PositionAxis):
    """No position encoding: ``encode`` returns the input unchanged.

    The model must infer position from the data distribution. ``offset`` is
    accepted for contract conformance and intentionally ignored.
    """

    def __init__(self, dim: int, n_heads: int, head_dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)

    def encode(self, x: Tensor, offset: int = 0) -> Tensor:
        return x
