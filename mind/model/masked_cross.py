"""MSG wrapper for cross-layer connection mutations (Faz 11).

`MaskedCross` is to `cross_connections[i]` what `MaskedBlock` is to
`blocks[i]`: it blends the output of a `base` module (the pre-mutation
cross-connection) with a `new` module (the post-mutation candidate), using a
scalar `mask` ramped from 0 to 1 over the probe. At mask=0 the output is the
base's output byte-exact; at mask=1 it's the new's output.

Forward signature mirrors the underlying cross-connection: `forward(x, prior)`
where `prior` is the list of prior layer outputs. Both branches are evaluated
during ramp (same compute trade-off as `MaskedBlock`).
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class MaskedCross(nn.Module):
    """Blend two cross-connection candidates by a scalar mask, 0→1."""

    def __init__(self, base: nn.Module, new: nn.Module) -> None:
        super().__init__()
        self.base = base
        self.new = new
        self.register_buffer("mask", torch.zeros((), dtype=torch.float32))

    @torch.no_grad()
    def set_mask(self, value: float) -> None:
        self.mask.fill_(min(1.0, max(0.0, float(value))))

    @torch.no_grad()
    def step_mask(self, ramp_steps: int) -> float:
        if ramp_steps <= 0:
            self.mask.fill_(1.0)
            return 1.0
        new_value = min(1.0, float(self.mask.item()) + 1.0 / ramp_steps)
        self.mask.fill_(new_value)
        return new_value

    @property
    def kuark_kind(self) -> str:
        return getattr(self.new, "kuark_kind", "unknown")

    def forward(
        self, x: torch.Tensor, prior: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        base_out = self.base(x, prior)
        if float(self.mask.item()) == 0.0:
            return base_out
        new_out = self.new(x, prior)
        m = self.mask.to(base_out.dtype)
        return (1.0 - m) * base_out + m * new_out
