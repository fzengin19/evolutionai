"""Common interface for all position-encoding kuark options.

Each position module may do two things at attention time:
  - `transform_qk(q, k)` — optionally rotate / project Q and K before
    score computation (used by RoPE, MLA-lite).
  - `attn_bias(seq_len)` — optionally return a (1, n_heads, s, s) additive
    bias tensor for the attention scores (used by Kerple).

The defaults are no-ops, so a subclass only overrides what it actually uses.
This lets the attention module call both hooks uniformly without branching on
position type.
"""
from __future__ import annotations

import torch
from torch import nn


class PositionModule(nn.Module):
    """Base for all position encoders. Subclass and override what you need."""

    def transform_qk(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(b, h, s, d) → (b, h, s, d) pair. Default: identity."""
        return q, k

    def attn_bias(self, seq_len: int) -> torch.Tensor | None:
        """Return additive bias of shape (1, n_heads, s, s), or None."""
        return None

    def reallocate(self, new_max_seq_len: int) -> None:
        """Reallocate position buffers to a larger max_seq_len.

        SkyLadder (Faz 9) calls this on every position module when the
        sequence ramp fires. Default: just update `self.max_seq_len` —
        modules that hold seq-shaped buffers (kerple's dist, rope's
        cos/sin) override and rebuild them.
        """
        if hasattr(self, "max_seq_len"):
            self.max_seq_len = int(new_max_seq_len)
