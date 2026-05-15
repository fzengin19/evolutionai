"""Adaptive probe-step count — shrink/grow the probe based on signal strength.

The single most expensive knob is `probe_steps` (5 candidates × N steps per
tournament). A long probe pays for itself only when the loss signal is weak
relative to step-to-step noise; when candidates are clearly separated, a
shorter probe gets the same verdict at a fraction of the cost.

Strategy (pure heuristic; no ML):
  - Track recent tournament composite spread (std across candidates).
  - If spread is high (clear winner) → shrink probe.
  - If spread is low (noise-bound) → grow probe.
  - Clamp inside `[min_steps, max_steps]` so we never go below the post-ramp
    window. Post-ramp window needs `>= 5` eval points × `eval_every` gap;
    `min_steps` is set so we always have at least 3 post-ramp evals.

The decision is made BETWEEN tournaments, never mid-probe.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mind.config import SELECTION, SelectionConfig


@dataclass
class AdaptiveKDecision:
    next_probe_steps: int
    rationale: str


def decide_probe_steps(
    recent_composite_spreads: list[float],
    current_probe_steps: int,
    cfg: SelectionConfig = SELECTION,
    min_steps: int | None = None,
    max_steps: int | None = None,
    target_spread: float = 0.8,
) -> AdaptiveKDecision:
    """Pick next tournament's probe step count.

    `recent_composite_spreads`: per-tournament std of composite scores. Most
    recent at the tail. Empty list → keep current.

    `target_spread`: the spread we want to see — a composite std of ~0.8σ
    means candidates are well-separated. Below that, the probe is noise-bound.
    """
    cur = int(current_probe_steps)
    floor = min_steps if min_steps is not None else max(cfg.probe_eval_count * 6, 30)
    ceiling = max_steps if max_steps is not None else 600

    if not recent_composite_spreads:
        return AdaptiveKDecision(cur, "no history; keep current")

    recent_avg = float(np.mean(recent_composite_spreads[-5:]))

    if recent_avg >= target_spread:
        # Strong signal — shrink probe by 20%.
        proposed = max(floor, int(cur * 0.8))
        return AdaptiveKDecision(
            proposed,
            f"spread {recent_avg:.2f} ≥ target {target_spread:.2f} → shrink to {proposed}",
        )
    if recent_avg < 0.5 * target_spread:
        # Probably noise-bound — grow probe by 25%.
        proposed = min(ceiling, int(cur * 1.25))
        return AdaptiveKDecision(
            proposed,
            f"spread {recent_avg:.2f} < {0.5 * target_spread:.2f} → grow to {proposed}",
        )

    return AdaptiveKDecision(cur, f"spread {recent_avg:.2f} in band; hold")
