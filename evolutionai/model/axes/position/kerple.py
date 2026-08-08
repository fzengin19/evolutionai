"""KERPLE position axis (plan section 1, position axis).

Kernelized relative position encoding (Chi et al. 2022). KERPLE adds a
per-head learnable additive bias to attention scores of the form
``b_ij = -r * log1p(p * |i - j|)`` with ``r, p > 0`` (parameterised as the
exponential of unconstrained scalars so the optimiser sees a flat
landscape). KERPLE acts on attention scores, not on the residual stream, so
``encode`` is a passthrough; the learned bias is exposed via ``attn_bias``
for the attention axis to consume.

LATENT: no attention axis currently reads ``attn_bias`` (the block wires the
plain score path), so selecting ``position="kerple"`` adds ZERO positional
signal today. This axis becomes effective only once an attention axis
consumes ``attn_bias``; until then it is defined but inert.
"""

from __future__ import annotations

import torch
from torch import Tensor

from evolutionai.model.axes.position.base import PositionAxis


class KerplePosition(PositionAxis):
    """Kernelized relative position bias (Chi et al. 2022).

    ``encode`` returns the input unchanged because KERPLE contributes an
    additive attention bias rather than transforming the query/key stream.
    The bias is produced by ``attn_bias(seq_len)`` and applied inside the
    attention axis. ``offset`` is accepted for contract conformance and
    intentionally ignored: relative distances ``|i - j|`` are shift-invariant.
    """

    def __init__(self, dim: int, n_heads: int, head_dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.log_r = torch.nn.Parameter(torch.zeros(n_heads))
        self.log_p = torch.nn.Parameter(torch.zeros(n_heads))

    def encode(self, x: Tensor, offset: int = 0) -> Tensor:
        return x

    def attn_bias(self, seq_len: int) -> Tensor:
        """Additive attention bias of shape ``(1, n_heads, seq_len, seq_len)``."""
        device = self.log_r.device
        idx = torch.arange(seq_len, dtype=torch.float32, device=device)
        dist = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()
        r = self.log_r.float().clamp(-2.0, 2.0).exp().view(self.n_heads, 1, 1)
        p = self.log_p.float().clamp(-2.0, 2.0).exp().view(self.n_heads, 1, 1)
        bias = -r * torch.log1p(p * dist)
        return bias.unsqueeze(0)
