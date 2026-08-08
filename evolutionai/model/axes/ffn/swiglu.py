"""SwiGLU FFN axis (the default)."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from evolutionai.model.axes.ffn.base import FFNAxis


class SwiGLUFFN(FFNAxis):
    """SwiGLU feed-forward axis: SiLU-gated linear unit.

    Three projections (LLaMA-style, no bias):
      ``w3(silu(w1(x)) * w2(x))`` -- the gate ``w1`` is passed through
    SiLU (swish) and multiplied elementwise with the up-projection
    ``w2``; ``w3`` projects back to the model dimension.
    """

    def __init__(self, dim: int, hidden_dim: int) -> None:
        nn.Module.__init__(self)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate = F.silu(self.w1(x))
        up = self.w2(x)
        return self.w3(gate * up)
