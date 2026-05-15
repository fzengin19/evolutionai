"""Warmup-Stable-Decay (WSD) learning rate scheduler.

Three phases over `total_steps`:
  1. **Warmup** — linear ramp from 0 to peak_lr over `warmup_steps`.
  2. **Stable** — peak_lr held until step `decay_start = total_steps - decay_steps`.
  3. **Decay** — cosine decay from peak_lr to min_lr over `decay_steps`.

Plus a **post-commit damping** multiplier applied AFTER the base curve.
When a tournament COMMITs, the engine rebuilds the AdamW optimizer; the
new (m, v) state has zero per-parameter adaptive-scaling history for the
first ~10-20 steps, so step direction is dominated by raw gradient noise
rather than smoothed momentum. Damping reduces LR by `damp_factor` at the
commit step and ramps back to 1.0 over `damp_window` steps, giving the
optimizer time to recalibrate without large gradient-tracking steps.

Master plan §17 Faz 3 exit: "WSD scheduler doğru: warmup → stable → decay".
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class WSDSchedule:
    peak_lr: float
    total_steps: int
    warmup_steps: int = 1500
    decay_steps: int = 0        # 0 → use 15% of total_steps
    min_lr: float = 1e-5
    # Post-commit damping (default off when damp_window=0)
    post_commit_damp_window: int = 100
    post_commit_damp_factor: float = 0.85

    def __post_init__(self) -> None:
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be ≥ 0")
        if self.decay_steps == 0:
            self.decay_steps = max(1, int(self.total_steps * 0.15))
        if self.warmup_steps + self.decay_steps > self.total_steps:
            raise ValueError(
                f"warmup ({self.warmup_steps}) + decay ({self.decay_steps}) "
                f"must be ≤ total_steps ({self.total_steps})"
            )
        if not (0.0 < self.post_commit_damp_factor <= 1.0):
            raise ValueError(
                f"post_commit_damp_factor must be in (0, 1]; got {self.post_commit_damp_factor}"
            )
        if self.post_commit_damp_window < 0:
            raise ValueError("post_commit_damp_window must be ≥ 0")

    def lr_at(self, step: int) -> float:
        """Base LR at a given step (0-indexed), pre-damping."""
        if step < self.warmup_steps:
            # Linear from 0 → peak_lr, anchored at step=warmup_steps.
            return self.peak_lr * (step + 1) / self.warmup_steps
        decay_start = self.total_steps - self.decay_steps
        if step < decay_start:
            return self.peak_lr
        # Cosine decay from peak_lr → min_lr.
        progress = (step - decay_start) / max(1, self.decay_steps - 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.peak_lr - self.min_lr) * cosine

    def damping_factor(self, steps_since_commit: int) -> float:
        """Linear interp: at 0 → `post_commit_damp_factor`; at window → 1.0.

        Returns 1.0 when `post_commit_damp_window == 0` (damping disabled)
        or when `steps_since_commit >= window`.
        """
        if self.post_commit_damp_window <= 0:
            return 1.0
        if steps_since_commit >= self.post_commit_damp_window:
            return 1.0
        if steps_since_commit < 0:
            return 1.0
        progress = steps_since_commit / self.post_commit_damp_window
        return self.post_commit_damp_factor + (1.0 - self.post_commit_damp_factor) * progress

    def lr_at_with_damping(self, step: int, last_commit_step: int | None) -> float:
        """LR with post-commit damping applied. Falls back to `lr_at` when no commit."""
        base = self.lr_at(step)
        if last_commit_step is None:
            return base
        return base * self.damping_factor(step - last_commit_step)

    def phase_at(self, step: int) -> str:
        if step < self.warmup_steps:
            return "warmup"
        if step < self.total_steps - self.decay_steps:
            return "stable"
        return "decay"


def apply_lr(optimizer, lr: float) -> None:
    """Set the LR on every param group of `optimizer`."""
    for g in optimizer.param_groups:
        g["lr"] = lr
