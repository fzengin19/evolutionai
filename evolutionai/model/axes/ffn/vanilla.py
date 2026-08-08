"""Vanilla FFN axis (two linear layers with a nonlinearity)."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from evolutionai.model.axes.ffn.base import FFNAxis


class VanillaFFN(FFNAxis):
    """Vanilla feed-forward axis: standard two-layer MLP with GELU.

    ``w2(gelu(w1(x)))`` -- up-project with ``w1`` (dim -> hidden_dim),
    apply GELU, then project back to the model dimension with ``w2``.
    """

    def __init__(self, dim: int, hidden_dim: int) -> None:
        nn.Module.__init__(self)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.gelu(self.w1(x)))
