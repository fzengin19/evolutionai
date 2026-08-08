"""Pre-RMS norm axis (the default)."""

from __future__ import annotations

import torch
from torch import Tensor

from evolutionai.core.interfaces.axes import PositionEncoding
from evolutionai.model.axes.norm.base import NormAxis
from evolutionai.model.primitives import rms_normalize


class PreRMSNorm(NormAxis):
    """Pre-norm with RMSNorm -- the default norm kind.

    The block normalizes the residual stream before the attention/FFN sublayer
    and adds the sublayer output as the residual: ``x = x + sublayer(norm(x))``.
    ``position`` is accepted for contract symmetry and is unused by plain RMS.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor, position: PositionEncoding) -> Tensor:
        return rms_normalize(x, self.weight, self.eps)
