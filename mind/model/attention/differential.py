"""Differential attention (Ye et al. 2024, ICLR 2025).

Each head splits its query/key projection into TWO halves. Two softmax
attention maps are computed and their difference (with a learned scalar λ
per head) becomes the final attention weight. Reduces hallucination /
attention-noise in autoregressive LMs; particularly useful for retrieval-
heavy tasks.

For V0 we keep `n_heads * head_dim` total Q/K size, but each head's keys
are split into two (head_dim/2 each). λ is a head-wise scalar initialized
to a small positive value.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from mind.model.position.base import PositionModule


class DifferentialAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, head_dim: int) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"DifferentialAttention needs even head_dim, got {head_dim}")
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.split = head_dim // 2
        inner = n_heads * head_dim
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.k_proj = nn.Linear(dim, inner, bias=False)
        self.v_proj = nn.Linear(dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, dim, bias=False)
        # Per-head λ initialized at 0.8 (paper's default base for shallow nets).
        self.lambda_param = nn.Parameter(torch.full((n_heads,), 0.8))

    def forward(self, x: torch.Tensor, position: PositionModule) -> torch.Tensor:
        b, s, _ = x.shape
        h, d, split = self.n_heads, self.head_dim, self.split
        q = self.q_proj(x).view(b, s, h, d).transpose(1, 2)  # (b, h, s, d)
        k = self.k_proj(x).view(b, s, h, d).transpose(1, 2)
        v = self.v_proj(x).view(b, s, h, d).transpose(1, 2)
        q, k = position.transform_qk(q, k)

        q1, q2 = q[..., :split], q[..., split:]
        k1, k2 = k[..., :split], k[..., split:]
        scale = 1.0 / (split ** 0.5)

        scores1 = torch.matmul(q1, k1.transpose(-2, -1)) * scale
        scores2 = torch.matmul(q2, k2.transpose(-2, -1)) * scale

        bias = position.attn_bias(s)
        if bias is not None:
            b_ = bias.to(scores1.dtype)
            scores1 = scores1 + b_
            scores2 = scores2 + b_

        causal = torch.triu(
            torch.ones(s, s, dtype=torch.bool, device=x.device), diagonal=1
        )
        neg = torch.finfo(scores1.dtype).min
        scores1 = scores1.masked_fill(causal, neg)
        scores2 = scores2.masked_fill(causal, neg)

        attn1 = F.softmax(scores1, dim=-1)
        attn2 = F.softmax(scores2, dim=-1)
        lam = self.lambda_param.view(1, h, 1, 1).to(attn1.dtype)
        attn = attn1 - lam * attn2

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, s, h * d)
        return self.o_proj(out)
