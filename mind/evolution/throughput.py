"""Wall-clock throughput budget for tournaments.

The engine spends time on:
  1. STEADY training (the main loop).
  2. EVALUATING (tournament probes).

If tournaments eat the budget, real training suffers. This module tracks the
ratio and tells the engine whether to fire the next tournament now or wait.

V0 budget: ≤ 25% of cumulative wall-clock spent in tournaments. Cheap to
adjust later — the controller exposes the target as a parameter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Phase = Literal["steady", "tournament"]


@dataclass
class ThroughputLedger:
    """Append-only ledger of (phase, duration_sec) pairs."""

    target_tournament_fraction: float = 0.25
    entries: list[tuple[Phase, float]] = field(default_factory=list)

    def record(self, phase: Phase, duration_sec: float) -> None:
        if duration_sec < 0:
            raise ValueError(f"negative duration {duration_sec}")
        self.entries.append((phase, float(duration_sec)))

    def total(self, phase: Phase | None = None) -> float:
        if phase is None:
            return sum(d for _, d in self.entries)
        return sum(d for p, d in self.entries if p == phase)

    def tournament_fraction(self) -> float:
        tot = self.total()
        if tot <= 0:
            return 0.0
        return self.total("tournament") / tot

    def is_over_budget(self) -> bool:
        return self.tournament_fraction() > self.target_tournament_fraction

    def steady_time_owed_sec(self) -> float:
        """How many extra seconds of steady training we need to balance.

        Solves: tournament_total / (tournament_total + steady_total + owed) = target
                owed = (tournament_total / target) - tournament_total - steady_total
        Clamped at 0 — if we're under budget, we owe nothing.
        """
        t = self.total("tournament")
        s = self.total("steady")
        if t <= 0:
            return 0.0
        owed = (t / self.target_tournament_fraction) - t - s
        return max(0.0, owed)
