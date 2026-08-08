"""Post-RMS norm axis.

LATENT: the block always wires PRE-norm, so the post-norm placement (norm
AFTER the residual sublayer) is not realized today -- selecting
``norm="post_rms"`` normalizes the same point a pre-norm would. Becomes
effective once the block consults the norm axis's placement (pre vs post).
"""

from __future__ import annotations

import torch
from torch import Tensor

from evolutionai.core.interfaces.axes import PositionEncoding
from evolutionai.model.axes.norm.base import NormAxis
from evolutionai.model.primitives import rms_normalize


class PostRMSNorm(NormAxis):
    """Post-norm with RMSNorm.

    The block applies ``forward`` to the residual sum AFTER the sublayer:
    ``x = norm(x + sublayer(x))``. ``position`` is accepted for contract
    symmetry and is unused by plain RMS.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor, position: PositionEncoding) -> Tensor:
        return rms_normalize(x, self.weight, self.eps)
