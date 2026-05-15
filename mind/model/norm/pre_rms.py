"""Pre-RMSNorm placement strategy — V0 default (Llama-style).

Applies RMSNorm BEFORE attention and BEFORE FFN, with two residual streams.
This file defines a placement strategy, not a normalization layer itself
(RMSNorm lives in `mind.model.primitives`). MIND_V2_MASTER_PLAN.md §5.4.
"""
from __future__ import annotations

import torch
from torch import nn

from mind.model.primitives import RMSNorm


class PreRMSStrategy(nn.Module):
    """Wraps an attention + ffn pair with pre-norms on each residual branch."""

    def __init__(self, dim: int, attn: nn.Module, ffn: nn.Module) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(dim)
        self.norm_ffn = RMSNorm(dim)
        self.attn = attn
        self.ffn = ffn

    def forward(self, x: torch.Tensor, position) -> torch.Tensor:
        x = x + self.attn(self.norm_attn(x), position)
        x = x + self.ffn(self.norm_ffn(x))
        return x
