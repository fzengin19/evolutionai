"""Sigmoid attention — softmax replaced by element-wise sigmoid.

Each (query, key) pair gets an independent gate in [0, 1], no row-wise
competition. Implies linear (rather than softmax-saturating) growth in
expressivity per key; produces "soft attention" rather than near-one-hot.

Niche choice; sometimes wins on small models per Ramapuram et al. 2024.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from mind.model.position.base import PositionModule


class SigmoidAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, head_dim: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        inner = n_heads * head_dim
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.k_proj = nn.Linear(dim, inner, bias=False)
        self.v_proj = nn.Linear(dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, dim, bias=False)
        self._cached_s = 0
        self._cached_log_s = 0.0

    def _log_seq_len(self, s: int) -> float:
        if self._cached_s != s:
            self._cached_s = int(s)
            self._cached_log_s = math.log(float(s))
        return self._cached_log_s

    def forward(self, x: torch.Tensor, position: PositionModule) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = position.transform_qk(q, k)

        scale = 1.0 / (self.head_dim ** 0.5)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        bias = position.attn_bias(s)
        if bias is not None:
            scores = scores + bias.to(scores.dtype)

        causal = torch.triu(
            torch.ones(s, s, dtype=torch.bool, device=x.device), diagonal=1
        )
        # Subtract log(s) to keep average gate magnitude ~ 1 (Ramapuram et al.).
        scores = scores - self._log_seq_len(s)
        attn = torch.sigmoid(scores).masked_fill(causal, 0.0)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim)
        return self.o_proj(out)
