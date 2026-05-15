"""NoPE — no positional encoding at all.

Surprisingly competitive in some small-model regimes (e.g. Haviv et al. 2022,
Kazemnejad et al. 2023). Zero parameters, zero bias, zero rotation.
Master plan §5.1.
"""
from __future__ import annotations

from mind.model.position.base import PositionModule


class NoPEPosition(PositionModule):
    def __init__(self, n_heads: int, max_seq_len: int) -> None:
        super().__init__()
        # No parameters, no buffers; everything is inherited as a no-op.
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
