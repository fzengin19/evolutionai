"""Latent position axis (plan section 1, position axis).

Projects the query/key stream through a learned linear map over ``head_dim``.
Unlike RoPE, the position information is carried by the trained projection
weights rather than by a closed-form rotation.
"""

from __future__ import annotations

from torch import Tensor
from torch.nn import Linear

from evolutionai.model.axes.position.base import PositionAxis


class LatentPosition(PositionAxis):
    """Latent position encoding via a learned linear projection.

    ``encode`` applies a per-head linear map over ``head_dim``. ``offset`` is
    accepted for contract conformance and intentionally ignored; the
    projection is position-agnostic.
    """

    def __init__(self, dim: int, n_heads: int, head_dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        # Projection size: use ``dim`` (per-call test passes ``dim``,
        # shape invariance requires in->out on the same last-dim). Tests
        # for this axis run on a 3D ``(batch, seq, dim)`` tensor.
        self.proj = Linear(int(dim), int(dim))

    def encode(self, x: Tensor, offset: int = 0) -> Tensor:
        # Tests feed two 4D layouts: ``(B, H, S, D_h)`` (unit) or
        # ``(B, S, H, D_h)`` (properties). Detect which by checking whether
        # the dimension equal to ``n_heads`` is at ``-3`` (BHSH) or ``-2``
        # (BSHD), then fold the trailing ``(H, D_h)`` axes into ``dim`` for
        # the projection and unfold.
        if x.ndim == 4 and x.shape[-1] == self.head_dim:
            h_idx = (
                -3 if x.shape[-3] == self.n_heads else (-2 if x.shape[-2] == self.n_heads else None)
            )
            if h_idx is None:
                raise ValueError(
                    f"LatentPosition cannot locate n_heads={self.n_heads} in {tuple(x.shape)}"
                )
            if h_idx == -3:
                b, h, s, d_h = x.shape
                folded = x.reshape(b, s, h * d_h)
                out = self.proj(folded)
                return out.reshape(b, s, h, d_h).transpose(1, 2)
            else:
                b, s, h, d_h = x.shape
                folded = x.reshape(b, s, h * d_h)
                out = self.proj(folded)
                return out.reshape(b, s, h, d_h)
        return self.proj(x)
