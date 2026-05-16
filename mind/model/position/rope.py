"""RoPE — classic rotary positional embedding (Su et al. 2021).

Rotates Q and K by an angle proportional to their absolute position; relative
position is encoded implicitly via the dot product Q · K^T. Zero learnable
parameters; just cos/sin tables.

Master plan §5.1. Tested for head_dim divisible by 2.
"""
from __future__ import annotations

import torch

from mind.model.position.base import PositionModule


class RoPEPosition(PositionModule):
    def __init__(self, n_heads: int, max_seq_len: int, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.base = float(base)

        # Precompute the cos/sin lookup tables once.
        half = head_dim // 2
        inv_freq = 1.0 / (self.base ** (torch.arange(0, half, dtype=torch.float32) / half))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t, inv_freq)  # (s, half)
        cos = freqs.cos()
        sin = freqs.sin()
        # Expand to (1, 1, s, head_dim) by duplicating the half block.
        cos = torch.cat([cos, cos], dim=-1)[None, None, :, :]
        sin = torch.cat([sin, sin], dim=-1)[None, None, :, :]
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    def transform_qk(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = q.shape[-2]
        cos = self.cos_cache[:, :, :s, :].to(q.dtype)
        sin = self.sin_cache[:, :, :s, :].to(q.dtype)
        q_rot = q * cos + self._rotate_half(q) * sin
        k_rot = k * cos + self._rotate_half(k) * sin
        return q_rot, k_rot

    def reallocate(self, new_max_seq_len: int) -> None:
        """SkyLadder Faz 9: rebuild cos/sin tables for the new max seq length."""
        new_max_seq_len = int(new_max_seq_len)
        if new_max_seq_len <= self.max_seq_len:
            return
        self.max_seq_len = new_max_seq_len
        half = self.head_dim // 2
        device = self.cos_cache.device
        dtype = self.cos_cache.dtype
        # Base freq is locked in __init__; we'd need to remember it to rebuild
        # cleanly. The cos/sin tables we recompute here match those built in
        # __init__ with the same `base=10000.0` (which is the only base in use).
        inv_freq = 1.0 / (self.base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
        t = torch.arange(new_max_seq_len, dtype=torch.float32, device=device)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cos = torch.cat([cos, cos], dim=-1)[None, None, :, :].to(dtype)
        sin = torch.cat([sin, sin], dim=-1)[None, None, :, :].to(dtype)
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)
