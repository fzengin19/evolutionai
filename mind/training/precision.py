"""FP16 AMP context + GradScaler wrapper + NaN/Inf detector.

Master plan §2.3 forces FP16 (no BF16 on RDNA2) and dynamic GradScaler.
This module owns *all* AMP-related state so engine.py stays clean.

Public API:
  - `PrecisionContext`: holds GradScaler + autocast dtype + underflow counter.
  - `nan_inf_check(tensor)`: returns ("nan", "inf", or "") if found.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class UnderflowLog:
    """Tracks GradScaler scale changes; an unscale → step-skip = underflow."""
    last_scale: float = 0.0
    skipped_steps: int = 0
    skip_events: list[int] = field(default_factory=list)  # global step indices

    def observe(self, step: int, scaler: torch.amp.GradScaler) -> None:
        new_scale = scaler.get_scale()
        if self.last_scale > 0 and new_scale < self.last_scale:
            # Scaler dropped its scale → optimizer step was skipped on this step.
            self.skipped_steps += 1
            self.skip_events.append(step)
        self.last_scale = new_scale


class PrecisionContext:
    """Wraps autocast + GradScaler so the engine doesn't deal with backend details."""

    def __init__(self, device: str = "cuda", dtype: str = "fp16", *, underflow_floor: float = 8.0) -> None:
        if dtype != "fp16":
            raise ValueError(
                f"Only fp16 is supported on RDNA2 (master plan §2.3); got {dtype!r}"
            )
        self.device = device
        self.dtype = torch.float16
        self.underflow_floor = float(underflow_floor)
        self._unscaled_this_step = False
        try:
            self.scaler = torch.amp.GradScaler(device)
        except TypeError:
            self.scaler = torch.amp.GradScaler()
        self.underflow = UnderflowLog(last_scale=self.scaler.get_scale())

    def autocast(self):
        return torch.amp.autocast(self.device, dtype=self.dtype)

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        return self.scaler.scale(loss)

    def step(self, optimizer: torch.optim.Optimizer, global_step: int) -> dict:
        """Run scaler.step + update; return metrics including underflow stats."""
        # Unscale grads so the engine can clip them on the original scale.
        if not self._unscaled_this_step:
            self.scaler.unscale_(optimizer)
            self._unscaled_this_step = True
        grad_norm = float(self._grad_norm(optimizer))
        # clipping is the engine's responsibility — we only unscale here.
        # The engine should call clip_grad_norm_ between unscale_ and step.
        self.scaler.step(optimizer)
        self.scaler.update()
        self._unscaled_this_step = False
        self.underflow.observe(global_step, self.scaler)
        return {
            "grad_norm": grad_norm,
            "scale": float(self.scaler.get_scale()),
            "underflow_skipped": self.underflow.skipped_steps,
        }

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        if self._unscaled_this_step:
            raise RuntimeError("PrecisionContext.unscale_() called twice in one optimizer step")
        self.scaler.unscale_(optimizer)
        self._unscaled_this_step = True

    def reset_at_step_end(self) -> None:
        self._unscaled_this_step = False

    def detect_scale_collapse(self) -> bool:
        return self.scaler.get_scale() < self.underflow_floor

    @staticmethod
    def _grad_norm(optimizer: torch.optim.Optimizer) -> torch.Tensor:
        params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        if not params:
            return torch.tensor(0.0)
        norms = torch.stack([p.grad.detach().float().norm(2) for p in params])
        return norms.norm(2)


def nan_inf_check(t: torch.Tensor) -> str:
    """Return 'nan' / 'inf' / '' depending on what (if anything) is bad."""
    if torch.isnan(t).any():
        return "nan"
    if torch.isinf(t).any():
        return "inf"
    return ""
