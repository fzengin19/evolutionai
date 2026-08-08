"""IdentityBlock: depth_explorer identity wrapper (used to probe depth effects).

Plan §3.4 — ``base`` ve ``new`` modulleri ozdestir (``_IdentityModule``).
Harman formulu her iki tarafta da identity ⇒ output her zaman input.
Mask arayuzu yine de integration stratejileri icin takip edilir.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from evolutionai.model.wrappers.base import MaskWrapper

__all__ = ["IdentityBlock"]


class _IdentityModule(nn.Module):
    """Trivial module that returns its input unchanged."""

    def forward(self, x: Tensor, *args: object, **kwargs: object) -> Tensor:
        return x


class IdentityBlock(MaskWrapper):
    """Identity mask wrapper for ``depth_explorer`` probes.

    ``base`` and ``new`` are both the same ``_IdentityModule`` instance, so
    the MSG blend always returns the input unchanged. The mask is still
    tracked through the inherited ``set_mask`` / ``step_mask`` API so
    integration strategies can treat the wrapper uniformly with
    ``MaskedBlock`` (mask=0 ramps in cleanly, mask=1 keeps identity).
    """

    def __init__(self, *, dim: int) -> None:
        identity = _IdentityModule()
        super().__init__(identity, identity)
        self.dim = int(dim)

    def forward(self, x: Tensor, prior: tuple[Tensor, ...] = ()) -> Tensor:
        # base and new are the same module; blend is a no-op.
        return x