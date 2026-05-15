"""Sandwich norm — normalize both BEFORE and AFTER each sublayer.

Each residual branch gets a pre-norm (input stabilization) and a post-norm
(output stabilization). 2× the norm parameters of pre/post-only, but often
the most stable choice for deeper models (Ding et al. 2021, "Cogview").
"""
from __future__ import annotations

import torch
from torch import nn

from mind.model.primitives import RMSNorm


class SandwichStrategy(nn.Module):
    def __init__(self, dim: int, attn: nn.Module, ffn: nn.Module) -> None:
        super().__init__()
        self.pre_attn = RMSNorm(dim)
        self.post_attn = RMSNorm(dim)
        self.pre_ffn = RMSNorm(dim)
        self.post_ffn = RMSNorm(dim)
        self.attn = attn
        self.ffn = ffn

    def forward(self, x: torch.Tensor, position) -> torch.Tensor:
        x = x + self.post_attn(self.attn(self.pre_attn(x), position))
        x = x + self.post_ffn(self.ffn(self.pre_ffn(x)))
        return x
