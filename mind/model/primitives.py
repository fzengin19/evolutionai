"""Shared low-level primitives — see MIND_V2_MASTER_PLAN.md §11.1.

For V0 this only contains RMSNorm. As axes grow new primitives (e.g. a shared
helper for low-rank projection used by MLA-lite) will be added here.
"""
from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (no bias, no centering)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute in fp32 for stability; cast back to input dtype.
        orig_dtype = x.dtype
        x32 = x.to(torch.float32)
        norm = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight).to(orig_dtype)
