"""Differential attention axis (Ye et al. 2024).

Realizes the SUBTRACTIVE differential-attention map that cancels
common-mode attention noise (the earlier form of this file only
CONCATENATED two heads -- a proxy that did NOT cancel noise; that is
now replaced):

    out = ( softmax(q1 k1^T / sqrt(d_half))
            - lambda * softmax(q2 k2^T / sqrt(d_half)) ) V

``q``/``k`` are split head-wise into two half-head-dim groups
(``q1,q2,k1,k2``); ``V`` is SHARED at full ``head_dim``. Because the value
matmul distributes over the map subtraction, the map form is realized with
two ``SDPA`` calls that share ``V``:

    out = SDPA(q1, k1, V) - lambda * SDPA(q2, k2, V)

with an EXPLICIT ``scale = 1/sqrt(d_half)`` -- NOT SDPA's default
``1/sqrt(head_dim)``, since the ``q`` passed is half-width. ``lambda`` is
the DiffTransformer learnable scalar

    lambda = exp(lq1 . lk1) - exp(lq2 . lk2) + lambda_init

initialised so the dot-products are zero at start => ``lambda ==
lambda_init``. A per-head sublayer RMSNorm and a ``(1 - lambda_init)``
output scale follow the paper, keeping the differential output's magnitude
comparable to plain softmax.

Function-preservation at growth-dock is provided by the enclosing
``MaskedBlock`` / ``MaskedCross`` gate (the whole new branch is gated to
~0 at dock), NOT by the axis's ``lambda`` -- so a non-zero ``lambda_init``
is safe for a from-scratch BASE layer while the growth catalog's dock
contract still holds.

``is_fast_path`` is ``True`` (two ``SDPA`` calls).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from evolutionai.model.axes.attention.base import BaseAttention
from evolutionai.model.primitives import rms_normalize

__all__ = ["DifferentialAttention"]


class DifferentialAttention(BaseAttention):
    """Differential attention: subtract two softmax maps with a learnable ``lambda``."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        *,
        qk_norm: bool = False,
        norm_eps: float = 1e-6,
        lambda_init: float = 0.8,
    ) -> None:
        BaseAttention.__init__(
            self, dim, n_heads, head_dim, qk_norm=qk_norm, norm_eps=norm_eps
        )
        # head_dim must be divisible by 4: the two differential groups each
        # take head_dim/2 dims, and the PAIR-PRESERVING split (see _attend)
        # needs head_dim/4 rotate_half pairs per group.
        if self.head_dim % 4 != 0:
            raise ValueError(
                f"differential attention needs head_dim % 4 == 0; got {self.head_dim}"
            )
        self.half = self.head_dim // 2
        self.quarter = self.head_dim // 4
        self.lambda_init = float(lambda_init)
        # DiffTransformer learnable-lambda re-parametrization: the four
        # vectors init to zero so both dot-products are 0 => lambda ==
        # lambda_init at start, then lambda is learned per layer.
        self.lambda_q1 = nn.Parameter(torch.zeros(self.half))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.half))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.half))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.half))
        # Per-head output sublayer norm (paper "GroupNorm") over head_dim.
        self.head_norm = nn.Parameter(torch.ones(self.head_dim))
        # Half-width SDPA scale: the paper's 1/sqrt(d_half). Passing this
        # explicitly is REQUIRED -- SDPA would otherwise use 1/sqrt(head_dim)
        # on the half-width q and silently mis-scale the map.
        self._half_scale = 1.0 / math.sqrt(self.half)

    def _lambda(self) -> Tensor:
        return (
            torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1))
            - torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2))
            + self.lambda_init
        )

    def _pair_split(self, t: Tensor) -> tuple[Tensor, Tensor]:
        # RoPE (rotate_half) is applied to the FULL head_dim upstream and
        # pairs dim i with dim i+half. A naive [:half] | [half:] split would
        # sever every rotation pair, corrupting BOTH the position signal and
        # the two differential maps. Group COMPLETE pairs instead: group 1
        # takes pairs {0..quarter-1} (dims [0:quarter] + [half:half+quarter]),
        # group 2 the rest -- so each group's q.k dot product keeps whole
        # RoPE pairs (a valid relative-position map over a frequency subset).
        q, h = self.quarter, self.half
        g1 = torch.cat([t[..., :q], t[..., h : h + q]], dim=-1)
        g2 = torch.cat([t[..., q:h], t[..., h + q :]], dim=-1)
        return g1, g2

    def _attend(
        self, q: Tensor, k: Tensor, v: Tensor, *, is_causal: bool = True,
    ) -> Tensor:
        q1, q2 = self._pair_split(q)
        k1, k2 = self._pair_split(k)
        # Shared full V; two half-width causal maps; SUBTRACT (not concat).
        attn1 = F.scaled_dot_product_attention(
            q1, k1, v, dropout_p=0.0, is_causal=is_causal, scale=self._half_scale,
        )
        attn2 = F.scaled_dot_product_attention(
            q2, k2, v, dropout_p=0.0, is_causal=is_causal, scale=self._half_scale,
        )
        out = attn1 - self._lambda() * attn2
        # Paper sublayer norm + (1 - lambda_init) magnitude match.
        out = rms_normalize(out, self.head_norm, self.norm_eps)
        return out * (1.0 - self.lambda_init)

    @property
    def is_fast_path(self) -> bool:
        return True
