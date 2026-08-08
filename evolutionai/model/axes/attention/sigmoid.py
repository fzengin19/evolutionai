"""Sigmoid-gated bilinear attention axis (softmax-free).

The softmax weight matrix is replaced by ``sigmoid(q k^T / sqrt(D) + b)``.
The result is a smooth positive gate (sigmoid) rather than a peaked
distribution (softmax); training signals propagate more uniformly
through the weight matrix. Custom kernel so ``is_fast_path`` is
``False``.

Unlike softmax, sigmoid weights are NOT normalised to sum to 1, so the
bias ``b`` must absorb the attended-key count or the output norm grows
linearly with position (~n/2 value vectors summed at init; measured
33.6x the softmax output RMS at seq 256 -- see
``experiments/growth_surrogate/2026-07-12-sigmoid-pathology``). Following
the sigmoid-attention stability recipe (arXiv 2409.04431) with the count
adapted to the causal contract: query position ``t`` attends ``t+1`` keys,
so ``b_t = -log(t+1)`` per row (constant ``-log(n)`` when non-causal),
keeping the expected weight mass O(1) at every position.
"""

from __future__ import annotations

import torch
from torch import Tensor

from evolutionai.model.axes.attention.base import BaseAttention

__all__ = ["SigmoidAttention"]


class SigmoidAttention(BaseAttention):
    """Sigmoid-gated bilinear attention: ``sigmoid(q k^T / sqrt(D) - log(n_keys)) @ v``."""

    def _attend(
        self, q: Tensor, k: Tensor, v: Tensor, *, is_causal: bool = True,
    ) -> Tensor:
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        s = logits.size(-1)
        counts = torch.arange(1, s + 1, device=logits.device, dtype=logits.dtype)
        if is_causal:
            logits = logits - counts.log().view(s, 1)
        else:
            logits = logits - counts[-1].log()
        weights = torch.sigmoid(logits)
        if is_causal:
            causal = torch.ones(s, s, dtype=torch.bool, device=weights.device).tril()
            weights = weights.masked_fill(~causal, 0.0)
        return torch.matmul(weights, v)

    @property
    def is_fast_path(self) -> bool:
        return False
