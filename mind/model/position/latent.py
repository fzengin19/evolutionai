"""MLA-lite latent position (DeepSeek V3 / V2 inspired).

Replaces standard MHA Q/K projections with a low-rank latent K that
compresses KV cache. This requires deep coupling with the attention module
(it doesn't just transform Q/K — it changes the K projection's effective
rank), and is therefore postponed until selection engine pressure can
justify the implementation complexity.

For Faz 4 we expose the class so the dispatcher accepts the name, but it
raises at instantiation. Master plan §5.1 keeps this in the kuark pool;
"implemented = in pool" — when the module ships in Faz 11 or later, the
dispatcher already routes to it.
"""
from __future__ import annotations

from mind.model.position.base import PositionModule


class LatentPosition(PositionModule):
    def __init__(self, n_heads: int, max_seq_len: int, head_dim: int) -> None:
        super().__init__()
        raise NotImplementedError(
            "MLA-lite latent position is reserved for a later faz; the "
            "low-rank latent KV requires attention-module changes that are "
            "out of scope for Faz 4 atom-swap testing."
        )
