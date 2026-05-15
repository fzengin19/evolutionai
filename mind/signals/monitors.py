"""Plato detector + simple training monitors (Faz 6/7).

The plato detector is the **only** thing that decides when a tournament fires.
It is pure-numpy and reads from the engine's running history (`EngineProgress.history`):
  [{step, loss, val_loss, lr}, ...]

Rules (all must hold for a positive detection):
  1. We're past `SignalsConfig.plato_min_steps_before_fire`.
  2. We're past the post-tournament rearm window.
  3. The WSD scheduler is in the `stable` phase.
  4. The EMA slope of val_loss over the last `plato_window_steps` is
     above `-threshold` (i.e. not dropping fast enough).

Why EMA on val_loss (not train_loss):
  train_loss is per-batch noisy and confounded by curriculum. val_loss on a
  fixed held-out slice is the cleaner signal we already log at val_every.

Returns a `PlatoSignal` with `fired: bool` and a `reason` string the engine
can surface in the UI / arena_log. Reason is human-readable, useful in logs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import mind.config as _config
from mind.config import SignalsConfig


@dataclass(frozen=True)
class PlatoSignal:
    fired: bool
    reason: str
    slope_per_100: float = 0.0   # measured slope (nat per 100 train-steps)


def _ema(xs: list[float], alpha: float) -> list[float]:
    out: list[float] = []
    s = 0.0
    for x in xs:
        s = alpha * x + (1.0 - alpha) * s if out else x
        out.append(s)
    return out


def _slope_per_100_steps(steps: list[int], values: list[float]) -> float:
    """Linear-regression slope (∂value/∂step) scaled to "per 100 steps"."""
    n = len(steps)
    if n < 2:
        return 0.0
    x = np.asarray(steps, dtype=float)
    y = np.asarray(values, dtype=float)
    # Fit y = a*x + b
    x_mean = x.mean()
    y_mean = y.mean()
    denom = float(((x - x_mean) ** 2).sum())
    if denom < 1e-9:
        return 0.0
    slope = float(((x - x_mean) * (y - y_mean)).sum() / denom)
    return slope * 100.0


def detect_plato(
    history: list[dict],
    current_step: int,
    scheduler_phase: str,
    last_tournament_step: int = -10**9,
    cfg: SignalsConfig | None = None,
) -> PlatoSignal:
    """Inspect history and decide whether to fire a tournament now.

    `history` is `EngineProgress.history` — a list of dicts with
    `{step, loss, val_loss, lr}`. Only rows where `val_loss` is a finite
    number are used (others are training-only logs).
    """
    if cfg is None:
        cfg = _config.SIGNALS
    if current_step < cfg.plato_min_steps_before_fire:
        return PlatoSignal(False, f"warmup: step {current_step} < {cfg.plato_min_steps_before_fire}")

    if current_step - last_tournament_step < cfg.rearm_after_tournament_steps:
        delta = current_step - last_tournament_step
        return PlatoSignal(False, f"post-tournament rearm: only {delta} steps since last tournament")

    if scheduler_phase != cfg.plato_require_phase:
        return PlatoSignal(False, f"scheduler phase '{scheduler_phase}' != '{cfg.plato_require_phase}'")

    # Collect (step, val_loss) pairs where val_loss is finite.
    pts = [(int(r["step"]), float(r["val_loss"])) for r in history
           if r.get("val_loss") is not None and np.isfinite(r["val_loss"])]
    pts = [p for p in pts if current_step - p[0] <= cfg.plato_window_steps]
    if len(pts) < 3:
        return PlatoSignal(False, f"not enough val_loss points in window ({len(pts)})")

    steps = [p[0] for p in pts]
    values = [p[1] for p in pts]
    smoothed = _ema(values, cfg.plato_ema_alpha)
    slope = _slope_per_100_steps(steps, smoothed)

    # Plato = val_loss not dropping fast enough. Slope is in nat/100step.
    # Negative slope = improving (loss going down). We fire if the slope is
    # less negative than -threshold (i.e. slope > -threshold).
    if slope > -cfg.plato_slope_threshold_nat_per_100_steps:
        return PlatoSignal(
            True,
            f"plato: slope {slope:.4f} nat/100step > -{cfg.plato_slope_threshold_nat_per_100_steps}",
            slope_per_100=slope,
        )

    return PlatoSignal(False, f"still improving: slope {slope:.4f}", slope_per_100=slope)
