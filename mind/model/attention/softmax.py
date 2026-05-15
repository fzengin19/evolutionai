"""Softmax multi-head attention — V0 default.

Uses torch.nn.functional.scaled_dot_product_attention with an additive mask
that combines the causal triangle with whatever bias the active position
module exposes (e.g. Kerple).

The attention API is uniform across all kuark options: it takes `(x,
position_module)` and lets the position module decide whether to (a) rotate
Q/K (`transform_qk`) and/or (b) add an attention-score bias (`attn_bias`).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from mind.model.position.base import PositionModule


class SoftmaxAttention(nn.Module):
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
        bias = position.attn_bias(s)

        # Causal mask folded into additive bias. We use a very negative value
        # (not -inf) so fp16 conversion is well-defined.
        causal = torch.triu(
            torch.ones(s, s, dtype=torch.bool, device=x.device), diagonal=1
        )
        if bias is None:
            attn_mask = torch.zeros(
                (1, self.n_heads, s, s), dtype=x.dtype, device=x.device
            )
        else:
            attn_mask = bias.to(x.dtype).expand(1, self.n_heads, s, s).clone()
        attn_mask.masked_fill_(causal, torch.finfo(x.dtype).min)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False
        )
        out = out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim)
        return self.o_proj(out)
