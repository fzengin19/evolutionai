"""SwiGLU FFN — V0 default (Llama-style).

Three weight matrices: gate, up, down. No biases.
  out = down( silu(gate(x)) * up(x) )

Param count: dim * hidden + dim * hidden + hidden * dim = 3 * dim * hidden.
For V0 (dim=128, hidden=384): 3 * 128 * 384 = 147,456 per layer.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
