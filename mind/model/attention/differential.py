"""Differential attention (Ye et al. 2024, ICLR 2025).

Each head splits its query/key projection into TWO halves. Two softmax
attention maps are computed and their difference (with a learned scalar λ
per head) becomes the final attention weight. Reduces hallucination /
attention-noise in autoregressive LMs; particularly useful for retrieval-
heavy tasks.

The module keeps `n_heads * head_dim` total Q/K size, and each head's keys are
split into two (head_dim/2 each). λ is initialized per layer.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from mind.model.position.base import PositionModule
from mind.model.primitives import RMSNorm


class DifferentialAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        *,
        lambda_init: float = 0.8,
        layer_idx: int = 0,
        depth: int = 1,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"DifferentialAttention needs even head_dim, got {head_dim}")
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.split = head_dim // 2
        if depth > 1:
            import math
            self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * max(0, int(layer_idx)))
        else:
            self.lambda_init = float(lambda_init)
        inner = n_heads * head_dim
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.k_proj = nn.Linear(dim, inner, bias=False)
        self.v_proj = nn.Linear(dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, dim, bias=False)
        self.lambda_q1 = nn.Parameter(torch.randn(n_heads, self.split) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(n_heads, self.split) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(n_heads, self.split) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(n_heads, self.split) * 0.1)
        self.head_norm = RMSNorm(head_dim, eps=1e-6)
        self.register_buffer("_causal_mask", torch.empty(0, 0, dtype=torch.bool), persistent=False)
        self._last_seq_len = 0

    def _get_causal_mask(self, s: int, device: torch.device) -> torch.Tensor:
        if self._last_seq_len != s or self._causal_mask.device != device:
            self._causal_mask = torch.triu(
                torch.ones(s, s, dtype=torch.bool, device=device),
                diagonal=1,
            )
            self._last_seq_len = s
        return self._causal_mask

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

        causal = self._get_causal_mask(s, x.device)
        neg = torch.finfo(scores1.dtype).min
        scores1 = scores1.masked_fill(causal, neg)
        scores2 = scores2.masked_fill(causal, neg)

        attn1 = F.softmax(scores1, dim=-1)
        attn2 = F.softmax(scores2, dim=-1)
        lam = (
            torch.exp((self.lambda_q1 * self.lambda_k1).sum(-1))
            - torch.exp((self.lambda_q2 * self.lambda_k2).sum(-1))
            + self.lambda_init
        )
        lam = lam.view(1, h, 1, 1).to(attn1.dtype)
        attn = attn1 - lam * attn2

        out = torch.matmul(attn, v)
        out = self.head_norm(out)
        out = out * (1.0 - self.lambda_init)
        out = out.transpose(1, 2).contiguous().view(b, s, h * d)
        return self.o_proj(out)
