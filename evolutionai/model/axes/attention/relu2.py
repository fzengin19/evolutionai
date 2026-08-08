"""ReLU^2 attention axis: softmax-free ReLU-gated bilinear attention.

Replaces the softmax weight matrix with ``relu(q) @ relu(k)^T`` rescaled
by the head dimension (Wortsman et al. 2023 "PrimEdge" family). Custom
kernel so ``is_fast_path`` is ``False``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from evolutionai.model.axes.attention.base import BaseAttention

__all__ = ["ReLU2Attention"]


class ReLU2Attention(BaseAttention):
    """ReLU-gated bilinear attention: ``relu(q) @ relu(k) @ v / head_dim``."""

    def _attend(
        self, q: Tensor, k: Tensor, v: Tensor, *, is_causal: bool = True,
    ) -> Tensor:
        qg = F.relu(q)
        kg = F.relu(k)
        weights = torch.matmul(qg, kg.transpose(-2, -1)) * self.scale
        if is_causal:
            s = weights.size(-1)
            causal = torch.ones(s, s, dtype=torch.bool, device=weights.device).tril()
            # Zero future weights so the bilinear mix cannot read ahead.
            weights = weights.masked_fill(~causal, 0.0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.matmul(weights, v)
