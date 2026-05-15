"""Vanilla two-layer MLP with ReLU — the classic transformer baseline.

Param count: dim * hidden + hidden * dim = 2 * dim * hidden.
Compared to SwiGLU's 3 * dim * hidden, vanilla MLP is 33% cheaper. The
selection engine's `ppg` metric (parameter-per-performance) is what
disciplines this trade-off; for some axis-swap probes vanilla wins on
parameter efficiency.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class VanillaMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)))
