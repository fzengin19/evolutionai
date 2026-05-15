"""GeGLU FFN — gated GELU variant (Shazeer 2020).

Identical structure to SwiGLU, but uses GELU instead of SiLU on the gate.
Same parameter count: 3 * dim * hidden.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GeGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))
