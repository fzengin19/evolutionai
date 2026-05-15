"""ReLU² FFN — squared-ReLU activation (So et al. 2021, Hua et al. 2022).

Same two-layer shape as vanilla MLP, but with relu(x)^2 instead of relu(x).
The square produces a sparser activation pattern and slightly higher
expressivity at similar FLOPs.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ReLU2FFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).pow(2))
