"""GeGLU FFN axis (Gaussian Error Gated Linear Unit)."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from evolutionai.model.axes.ffn.base import FFNAxis


class GeGLUFFN(FFNAxis):
    """GeGLU feed-forward axis: GELU-gated linear unit.

    Three projections (PaLM-style, no bias):
      ``w3(gelu(w1(x)) * w2(x))`` -- the gate ``w1`` is passed through
    GELU and multiplied elementwise with the up-projection ``w2``;
    ``w3`` projects back to the model dimension.
    """

    def __init__(self, dim: int, hidden_dim: int) -> None:
        nn.Module.__init__(self)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate = F.gelu(self.w1(x))
        up = self.w2(x)
        return self.w3(gate * up)
