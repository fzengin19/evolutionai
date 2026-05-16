"""Kerple log-kernelized relative position bias — V0 default.

Chi et al. 2022 (NeurIPS). Adds a per-head learnable additive bias to attention
scores of the form  b_ij = -r * log(1 + p * |i - j|), where r and p are
strictly positive (parameterized via exp of an unconstrained scalar so the
optimizer sees a flat landscape).

Two learnable parameters per head (matches MIND_V2_MASTER_PLAN.md §5.1).
"""
from __future__ import annotations

import torch
from torch import nn

from mind.model.position.base import PositionModule


class KerplePositionBias(PositionModule):
    def __init__(self, n_heads: int, max_seq_len: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len

        # Initialize r ≈ 1.0 and p ≈ 1.0 (so log_* = 0).
        self.log_r = nn.Parameter(torch.zeros(n_heads))
        self.log_p = nn.Parameter(torch.zeros(n_heads))

        # Precompute |i - j| as a fp32 buffer; non-persistent so checkpoints
        # don't store it (will be regenerated on load).
        i = torch.arange(max_seq_len, dtype=torch.float32)
        dist = (i.unsqueeze(0) - i.unsqueeze(1)).abs()  # (s, s)
        self.register_buffer("dist", dist, persistent=False)

    def attn_bias(self, seq_len: int) -> torch.Tensor:
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"seq_len={seq_len} exceeds max_seq_len={self.max_seq_len}"
            )
        r = self.log_r.exp().view(self.n_heads, 1, 1)
        p = self.log_p.exp().view(self.n_heads, 1, 1)
        d = self.dist[:seq_len, :seq_len].unsqueeze(0)
        bias = -r * torch.log1p(p * d)
        return bias.unsqueeze(0)  # (1, n_heads, s, s)

    def reallocate(self, new_max_seq_len: int) -> None:
        """SkyLadder Faz 9: rebuild the `dist` buffer on a larger grid."""
        new_max_seq_len = int(new_max_seq_len)
        if new_max_seq_len <= self.max_seq_len:
            return
        self.max_seq_len = new_max_seq_len
        device = self.dist.device
        dtype = self.dist.dtype
        i = torch.arange(new_max_seq_len, dtype=dtype, device=device)
        dist = (i.unsqueeze(0) - i.unsqueeze(1)).abs()
        # Re-register so the device/dtype propagate to subsequent .to() calls.
        self.register_buffer("dist", dist, persistent=False)
