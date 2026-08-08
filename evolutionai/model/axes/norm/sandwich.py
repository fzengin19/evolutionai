"""Sandwich norm axis (norm before and after residual).

LATENT: the block always wires PRE-norm, so the second (post-residual) norm
of the sandwich is not realized today -- selecting ``norm="sandwich"``
behaves as a plain pre-norm. Becomes effective once the block consults the
norm axis's placement (pre / post / both).
"""

from __future__ import annotations

import torch
from torch import Tensor

from evolutionai.core.interfaces.axes import PositionEncoding
from evolutionai.model.axes.norm.base import NormAxis
from evolutionai.model.primitives import rms_normalize


class SandwichNorm(NormAxis):
    """Sandwich norm: RMSNorm before AND after the residual sublayer.

    The block wires ``x = x + post(sublayer(pre(x)))``. This axis owns both
    normalization scales; ``forward`` applies them in sequence (pre then post)
    to the stream so the isolated axis yields a normalized, shape-preserving
    output. ``position`` is accepted for contract symmetry and is unused.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.pre_weight = torch.nn.Parameter(torch.ones(dim))
        self.post_weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor, position: PositionEncoding) -> Tensor:
        x = rms_normalize(x, self.pre_weight, self.eps)
        return rms_normalize(x, self.post_weight, self.eps)
