"""ReLU² (squared-ReLU) attention — naturally sparse, no softmax.

Scores are squared and then L1-normalized along the key dimension. This
produces a sparser attention map than softmax (Hua et al. 2022, "Transformer
Quality in Linear Time"), often with similar quality at small model scales.

We implement this without `scaled_dot_product_attention` because SDPA only
supports softmax; the kernel cost is acceptable for V0 (seq=256, 4 heads).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from mind.model.position.base import PositionModule


class ReLU2Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int, head_dim: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        inner = n_heads * head_dim
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.k_proj = nn.Linear(dim, inner, bias=False)
        self.v_proj = nn.Linear(dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, dim, bias=False)

    def forward(self, x: torch.Tensor, position: PositionModule) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = position.transform_qk(q, k)

        scale = 1.0 / (self.head_dim ** 0.5)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (b, h, s, s)

        bias = position.attn_bias(s)
        if bias is not None:
            scores = scores + bias.to(scores.dtype)

        # ReLU squared, then causal mask, then L1-normalize per row.
        attn = F.relu(scores).pow(2)
        causal = torch.triu(
            torch.ones(s, s, dtype=torch.bool, device=x.device), diagonal=1
        )
        attn = attn.masked_fill(causal, 0.0)
        denom = attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        attn = attn / denom

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim)
        return self.o_proj(out)
