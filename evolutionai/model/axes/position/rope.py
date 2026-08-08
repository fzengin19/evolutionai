"""Rotary position embedding (RoPE) axis (plan section 1, position axis).

Applies the rotary rotation of Su et al. 2021 to the last dimension of the
query/key stream. Each token ``i`` has its paired head-dim channels rotated
by an angle proportional to the absolute position ``offset + i``, so that
the query-key dot product depends on relative position only. The rotation
is an orthogonal transform: the per-head last-dim norm is preserved exactly.
"""

from __future__ import annotations

import torch
from torch import Tensor

from evolutionai.model.axes.position.base import PositionAxis


class RoPEPosition(PositionAxis):
    """Rotary position embedding (Su et al. 2021).

    ``offset`` shifts the position index, which supports cached generation
    and cross-attention key positions. ``encode`` works on the last two
    dims ``(seq_len, last_dim)`` and broadcasts over any leading dims;
    the rotation is applied to whatever ``last_dim`` the caller passes in,
    matching the underlying per-head stream size.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        *,
        base: float = 10000.0,
    ) -> None:
        super().__init__()
        # The rotary frequencies scale by the last-dim of the stream; accept
        # both ``head_dim`` (per-head post-split) and ``dim`` (pre-split) by
        # using whatever the first encode sees. We just need a positive base.
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.base = float(base)
        # cos/sin recompute cache (perf): the rotary table for a fixed
        # ``(last_dim, seq_len, offset, dtype, device)`` is identical on
        # every step. Attention calls ``encode`` twice per block per step
        # (Q and K), so recomputing the table dominates nothing but is pure
        # wasted work; cache it. Values are byte-identical to recomputing.
        # Stable training shapes keep this dict tiny (a handful of keys).
        self._cos_sin_cache: dict[
            tuple[int, int, int, torch.dtype, str], tuple[Tensor, Tensor]
        ] = {}

    def _cos_sin(
        self,
        last_dim: int,
        seq_len: int,
        offset: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        if last_dim % 2 != 0:
            raise ValueError(f"RoPE requires even last_dim, got {last_dim}")
        key = (last_dim, seq_len, offset, dtype, str(device))
        cached = self._cos_sin_cache.get(key)
        if cached is not None:
            return cached
        half = last_dim // 2
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half)
        )
        positions = torch.arange(seq_len, dtype=torch.float32, device=device) + offset
        freqs = torch.einsum("i,j->ij", positions, inv_freq)
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
        result = (cos.to(dtype=dtype), sin.to(dtype=dtype))
        self._cos_sin_cache[key] = result
        return result

    @staticmethod
    def _rotate_half(x: Tensor) -> Tensor:
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    def encode(self, x: Tensor, offset: int = 0) -> Tensor:
        seq_len = x.shape[-2]
        last_dim = x.shape[-1]
        cos, sin = self._cos_sin(last_dim, seq_len, offset, x.dtype, x.device)
        lead = x.ndim - 2
        cos = cos.view((1,) * lead + (seq_len, last_dim))
        sin = sin.view((1,) * lead + (seq_len, last_dim))
        return x * cos + self._rotate_half(x) * sin
