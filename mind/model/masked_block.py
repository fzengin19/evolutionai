"""MSG (Mask-Scaled Gating) zırhı — function-preserving block swap.

Master plan §1.4 #5: every new gene starts with mask=0 so the ana model's
output is byte-exact unchanged at injection time. The mask then ramps from
0 → 1 over `ratio × probe_steps` (ratio comes from SelectionConfig; default
0.3), letting the new configuration "wake up" gradually. The remaining
`(1-ratio) × probe_steps` is pure training of the new branch at mask=1 —
that's where the mutation's actual quality gets measured.

  output = (1 - mask) * base_out  +  mask * new_out

At mask=0, output == base_out byte-exact (float multiplication of 0 is
exact). At mask=1, output == new_out. Both branches always run forward
during ramp so the new branch's parameters can receive gradient as mask
grows; computing them is the 25% compute overhead per probe step on V0.

The MaskedBlock is a drop-in replacement for a plain `Block` in the
`MindModel.blocks` ModuleList — same forward signature, same dtype.
"""
from __future__ import annotations

import torch
from torch import nn


class MaskedBlock(nn.Module):
    """Holds two block configs and blends their outputs by a scalar mask."""

    def __init__(self, base: nn.Module, new: nn.Module) -> None:
        super().__init__()
        self.base = base
        self.new = new
        target_device = torch.device("cpu")
        for p in base.parameters():
            target_device = p.device
            break
        # Mask lives on the same device as the base block's parameters.
        # `register_buffer` makes it move with .cuda()/.to() and serialize in
        # checkpoints (so resuming mid-ramp picks up the correct mask value).
        self.register_buffer("mask", torch.zeros((), dtype=torch.float32, device=target_device))
        self._mask_val: float = 0.0

    @torch.no_grad()
    def set_mask(self, value: float) -> None:
        value = min(1.0, max(0.0, float(value)))
        self._mask_val = value
        self.mask.fill_(value)

    @torch.no_grad()
    def step_mask(self, ramp_steps: int) -> float:
        """Advance the mask one step along a linear 0→1 ramp; return new value."""
        if ramp_steps <= 0:
            self._mask_val = 1.0
            self.mask.fill_(1.0)
            return 1.0
        new_value = min(1.0, self._mask_val + 1.0 / ramp_steps)
        self._mask_val = new_value
        self.mask.fill_(new_value)
        return new_value

    @property
    def kuark_config(self) -> dict[str, str]:
        """Surface the *new* config for inspection (the active target)."""
        return getattr(self.new, "kuark_config", {})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fast path: pure base when mask is exactly 0 (e.g. immediately after
        # injection). Saves the second forward pass.
        if self._mask_val == 0.0:
            return self.base(x)
        if self._mask_val == 1.0:
            return self.new(x)
        base_out = self.base(x)
        new_out = self.new(x)
        # Cast mask to whatever dtype the outputs use (fp16 under autocast).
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


def msg_ramp_steps(probe_steps: int, ratio: float = 0.3) -> int:
    """Mask ramps over `ratio × probe_steps` (default 0.3).

    The default was 0.6 in the original master plan, but that left only 40%
    of the probe at mask=1 — and combined with probe_steps=300 the new gene
    saw only ~120 fully-unmasked training steps versus the base's 1000s of
    pretrained ones. We bias toward more pure training of the new branch.
    The ratio is passed through SelectionConfig.mask_ramp_ratio.
    """
    return max(1, int(ratio * probe_steps))
