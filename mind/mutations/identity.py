"""Identity Block — placeholder layer for function-preserving depth mutations.

Used by:
  - A2 ADD (Faz 10): wrap the new layer as ``MaskedBlock(base=Identity, new=NewBlock)``.
    With mask=0 the inserted slot is a no-op; the MSG ramp blends in the new
    block's contribution. After COMMIT the MaskedBlock is replaced with `new`,
    so the IdentityBlock disappears from the final topology.
  - A3 REMOVE (Faz 10): wrap an existing layer as ``MaskedBlock(base=block, new=Identity)``.
    Mask ramps the layer's contribution to zero; after COMMIT the absorb step
    deletes the MaskedBlock from `model.blocks`, removing the layer entirely.

By design `IdentityBlock` carries **zero parameters** and `forward(x) = x`.
"""
from __future__ import annotations

import torch
from torch import nn


class IdentityBlock(nn.Module):
    """Zero-parameter pass-through Block — `forward(x) = x`."""

    def __init__(self) -> None:
        super().__init__()
        # Tag so introspection (web UI, debugging) can recognize it.
        self.kuark_config: dict[str, str] = {
            "position": "identity",
            "attention": "identity",
            "ffn": "identity",
            "norm": "identity",
            "cross_layer": "none",
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
