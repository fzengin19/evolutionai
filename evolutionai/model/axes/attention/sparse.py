"""Windowed sparse attention axis (sliding window + periodic global anchors).

Archive-proven local-recall design: query ``q`` may attend key ``k`` iff
``k <= q`` (causal) AND (``q - k < window`` OR ``k % anchor_period == 0``).
The sliding window provides cheap local recall; the periodic anchor
columns stay globally visible so long-range signal survives past the
window edge. For ``seq <= window`` the mask degenerates to full causal
attention. The mask feeds ``F.scaled_dot_product_attention`` as a bool
``attn_mask`` (fused masked-softmax kernel); ``is_fast_path`` stays
``False`` because an arbitrary mask excludes the flash backend.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import Tensor

from evolutionai.model.axes.attention.base import BaseAttention

__all__ = ["SparseAttention", "allowed_keys"]

# Base-run spec constants (docs/plans/2026-07-02-base-plan.md): fixed by
# design, not knobs -- they change only via a deliberate spec commit.
WINDOW = 128
ANCHOR_PERIOD = 16

# The mask is a pure function of (seq, window, anchor_period, device) and is
# rebuilt on every forward across all sparse layers with an identical seq;
# caching it removes those redundant arange/compare allocations. Bool masks
# carry no dtype variance, so device is the only tensor-identity axis (keyed by
# str so ``cuda`` and ``cuda:0`` collapse to one entry). The cache is bounded so
# a seq-len curriculum ramp cannot grow it without limit; oldest entries are
# evicted first. Module-level state only -- nothing is registered as a buffer,
# so checkpoint state dicts are unaffected.
_MASK_CACHE_MAXSIZE = 8
_mask_cache: "OrderedDict[tuple[int, int, int, str], Tensor]" = OrderedDict()

# CUDA fast path: FlexAttention compiles the window+anchor pattern into a
# block-sparse fused kernel that SKIPS masked blocks instead of computing
# the full (T, T) score tensor (measured 6.9x over SDPA+attn_mask at seq
# 2048 on the base GPU, parity ~1e-6). The compiled kernel and the block
# masks are cached at module level; nothing is a module buffer, so
# checkpoint state dicts are unaffected. CPU keeps the SDPA path (no
# triton there, and tests would pay a pointless compile).
_BLOCK_MASK_CACHE_MAXSIZE = 8
_block_mask_cache: "OrderedDict[tuple[int, int, int, str], object]" = OrderedDict()
_flex_attention_compiled = None


def _flex_attention():
    global _flex_attention_compiled  # noqa: PLW0603 - module-level lazy singleton
    if _flex_attention_compiled is None:
        from torch.nn.attention.flex_attention import flex_attention

        _flex_attention_compiled = torch.compile(flex_attention)
    return _flex_attention_compiled


def _flex_block_mask(seq: int, window: int, anchor_period: int, device: torch.device):
    key = (seq, window, anchor_period, str(device))
    cached = _block_mask_cache.get(key)
    if cached is not None:
        _block_mask_cache.move_to_end(key)
        return cached
    from torch.nn.attention.flex_attention import create_block_mask

    def _mask_mod(b, h, q_idx, k_idx):  # noqa: ANN001, ANN202 - flex contract
        del b, h
        return (k_idx <= q_idx) & (
            ((q_idx - k_idx) < window) | ((k_idx % anchor_period) == 0)
        )

    block_mask = create_block_mask(
        _mask_mod, B=None, H=None, Q_LEN=seq, KV_LEN=seq, device=device,
    )
    _block_mask_cache[key] = block_mask
    if len(_block_mask_cache) > _BLOCK_MASK_CACHE_MAXSIZE:
        _block_mask_cache.popitem(last=False)
    return block_mask


def allowed_keys(
    seq: int, window: int, anchor_period: int, *, device: torch.device | None = None
) -> Tensor:
    """Boolean ``(seq, seq)`` mask; ``mask[q, k]`` is True iff query ``q`` may attend key ``k``.

    Pure function of the three integers, testable without instantiating the
    attention module. Causality is part of the definition: no future key is
    ever allowed.

    The result is cached and returned as-is; callers must treat it as read-only
    (the module only reads it via ``~mask``, which allocates a fresh tensor).
    """
    key = (seq, window, anchor_period, str(device))
    cached = _mask_cache.get(key)
    if cached is not None:
        _mask_cache.move_to_end(key)
        return cached
    q_idx = torch.arange(seq, device=device).unsqueeze(1)
    k_idx = torch.arange(seq, device=device).unsqueeze(0)
    causal = k_idx <= q_idx
    local = (q_idx - k_idx) < window
    anchor = (k_idx % anchor_period) == 0
    mask = causal & (local | anchor)
    _mask_cache[key] = mask
    if len(_mask_cache) > _MASK_CACHE_MAXSIZE:
        _mask_cache.popitem(last=False)
    return mask


class SparseAttention(BaseAttention):
    """Windowed sparse attention: sliding window + periodic anchor keys, causal."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        *,
        window: int = WINDOW,
        anchor_period: int = ANCHOR_PERIOD,
        qk_norm: bool = False,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__(dim, n_heads, head_dim, qk_norm=qk_norm, norm_eps=norm_eps)
        if window < 1 or anchor_period < 1:
            raise ValueError("window and anchor_period must be >= 1")
        self.window = int(window)
        self.anchor_period = int(anchor_period)

    def _attend(
        self, q: Tensor, k: Tensor, v: Tensor, *, is_causal: bool = True,
    ) -> Tensor:
        if not is_causal:
            raise ValueError(
                "SparseAttention is causal by definition; the windowed mask embeds causality"
            )
        s = q.size(-2)
        if q.is_cuda:
            # Block-sparse fused kernel: masked blocks are never computed.
            block_mask = _flex_block_mask(s, self.window, self.anchor_period, q.device)
            return _flex_attention()(q, k, v, block_mask=block_mask, scale=self.scale)
        # CPU path: SDPA with the cached bool mask. Broadcast over
        # (batch, heads); every query can at least see itself
        # (q - q = 0 < window), so no softmax row is fully masked. A True
        # entry means "may attend" -- exactly SDPA's bool-mask convention.
        allowed = allowed_keys(s, self.window, self.anchor_period, device=q.device)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed, dropout_p=0.0, scale=self.scale,
        )

    @property
    def is_fast_path(self) -> bool:
        return False
