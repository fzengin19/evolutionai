"""Post-RMSNorm placement — classical "post-norm" transformer.

Normalizes AFTER the residual add (original Vaswani 2017 transformer style).
Higher gradient variance in deep nets but can be more expressive in shallow
ones; the selection engine decides which wins.
"""
from __future__ import annotations

import torch
from torch import nn

from mind.model.primitives import RMSNorm


class PostRMSStrategy(nn.Module):
    def __init__(self, dim: int, attn: nn.Module, ffn: nn.Module) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(dim)
        self.norm_ffn = RMSNorm(dim)
        self.attn = attn
        self.ffn = ffn

    def forward(self, x: torch.Tensor, position) -> torch.Tensor:
        x = self.norm_attn(x + self.attn(x, position))
        x = self.norm_ffn(x + self.ffn(x))
        return x
