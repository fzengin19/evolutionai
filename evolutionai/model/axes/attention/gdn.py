"""Gated DeltaNet axis (Yang et al. 2024, arXiv 2412.06464).

Linear-attention family: a fast-weight ("delta rule") state updated per
token with a learned gated decay -- a fundamentally different sequence
mixer from softmax attention and from the SSD scan (mamba2). Validated
for this project in the gfamodel arena (2026-07): a GDN-dominant hybrid
beat an equal-wall-time strong-softmax arm on all 3 seeds
(``/home/cachyos/projects/gfamodel/arena_results.jsonl``).

The implementation wraps ``fla.layers.GatedDeltaNet`` from the
``flash-linear-attention`` package in EXACTLY the arena-winning
configuration (``expand_v=2``, chunked kernel, output gate, causal short
conv) so the arena evidence transfers 1:1. The wrapper follows the
``mamba2`` optional-kernel convention: the import is lazy + guarded, so
the ``evolutionai`` package imports fine without ``fla``; only
CONSTRUCTING the axis requires it. The fla kernels are Triton-based --
forward requires CUDA inputs (this project's tests are GPU-mandatory).

Contract notes:

* ``position`` is ignored -- like the mamba axes, the recurrent decay +
  short conv carry position implicitly, so gdn layers pair with NoPE.
* ``qk_norm`` is accepted for the registry contract but unused: the fla
  layer normalises q/k internally (L2 per head) and gates its output
  through a fused RMSNorm, so an extra external qk-norm would double-apply.
* Causality was verified empirically at dock dims (perturb tokens >= t,
  outputs < t bit-identical) -- the next-token contract of plan §3.1.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from evolutionai.core.interfaces.axes import AttentionAxis

__all__ = ["GDNAttention", "fla_gdn_available"]

try:  # pragma: no cover - availability depends on the runtime environment
    from fla.layers import GatedDeltaNet as _FlaGatedDeltaNet

    _HAS_FLA = True
except Exception:  # noqa: BLE001 - any import failure means the axis is absent
    _FlaGatedDeltaNet = None
    _HAS_FLA = False


def fla_gdn_available() -> bool:
    """Whether the ``flash-linear-attention`` GatedDeltaNet layer imported."""
    return _HAS_FLA


class GDNAttention(AttentionAxis):
    """Gated DeltaNet sequence mixer behind the attention-axis contract.

    Interface matches every attention axis: ``__init__(dim, n_heads,
    head_dim, *, qk_norm=...)`` and ``forward(x, position)`` accepting a
    3-D ``(b, s, dim)`` or head-split 4-D ``(b, heads, s, head_dim)``
    tensor and returning the same rank.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        *,
        qk_norm: bool = False,
        norm_eps: float = 1e-6,
    ) -> None:
        if not _HAS_FLA:
            raise ImportError(
                "attention kind 'gdn' needs the flash-linear-attention package "
                "(fla) -- not importable in this environment"
            )
        nn.Module.__init__(self)
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.qk_norm = bool(qk_norm)  # contract kwarg; fla normalises internally
        self.norm_eps = float(norm_eps)
        # Arena-winning configuration, verbatim (gfamodel arm C).
        self.inner = _FlaGatedDeltaNet(
            hidden_size=self.dim,
            head_dim=self.head_dim,
            num_heads=self.n_heads,
            expand_v=2,
            mode="chunk",
            use_gate=True,
            use_short_conv=True,
            conv_size=4,
        )

    @property
    def is_fast_path(self) -> bool:
        # Chunked Triton kernel -- no Python loop over the sequence.
        return True

    def forward(self, x: Tensor, position: object) -> Tensor:
        if x.dim() == 4 and x.shape[1] == self.n_heads and x.shape[-1] == self.head_dim:
            b, h, s, d_h = x.shape
            x3 = x.permute(0, 2, 1, 3).contiguous().view(b, s, h * d_h)
            out3, _, _ = self.inner(x3)
            return out3.view(b, s, h, d_h).permute(0, 2, 1, 3).contiguous()
        out, _, _ = self.inner(x)
        return out
