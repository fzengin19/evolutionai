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
        target_device = torch.device("cpu")
        for p in base.parameters():
            target_device = p.device
            break
        self.register_buffer("mask", torch.zeros((), dtype=torch.float32, device=target_device))
        self._mask_val: float = 0.0

    @torch.no_grad()
    def set_mask(self, value: float) -> None:
        value = min(1.0, max(0.0, float(value)))
        self._mask_val = value
        self.mask.fill_(value)

    @torch.no_grad()
    def step_mask(self, ramp_steps: int) -> float:
        if ramp_steps <= 0:
            self._mask_val = 1.0
            self.mask.fill_(1.0)
            return 1.0
        new_value = min(1.0, self._mask_val + 1.0 / ramp_steps)
        self._mask_val = new_value
        self.mask.fill_(new_value)
        return new_value

    @property
    def kuark_kind(self) -> str:
        return getattr(self.new, "kuark_kind", "unknown")

    def forward(
        self, x: torch.Tensor, prior: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        if self._mask_val == 0.0:
            return self.base(x, prior)
        if self._mask_val == 1.0:
            return self.new(x, prior)
        base_out = self.base(x, prior)
        new_out = self.new(x, prior)
        m = self.mask.to(base_out.dtype)
        return (1.0 - m) * base_out + m * new_out

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        key = prefix + "mask"
        if key in state_dict:
            try:
                self._mask_val = float(state_dict[key].detach().cpu().item())
            except Exception:
                self._mask_val = 0.0
        else:
            self._mask_val = 0.0
            self.mask.fill_(0.0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )
