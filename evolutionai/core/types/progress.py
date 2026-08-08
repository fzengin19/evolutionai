"""Progress, bests, and RunState checkpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class RunStatePhase(StrEnum):
    """Phases of the long-running growth controller."""

    STEADY = "steady"
    EVALUATING = "evaluating"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    IDLE = "idle"


@dataclass(frozen=True)
class ProgressSnapshot:
    """One row in the training progress log."""

    step: int
    loss: float
    val_loss: float | None
    lr: float
    extras: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Bests:
    """Best metric seen so far (for watchdog, rollback, plateau)."""

    best_val_loss: float
    best_step: int
    plateau_steps: int = 0


@dataclass
class RunState:
    """Full resumable state for the growth loop (plan §3.7 orchestration).

    Mutable on purpose — gets serialized via CheckpointStore between phases.
    """

    phase: RunStatePhase
    remaining_budget_steps: int
    remaining_budget_mutations: int
    current_tournament_id: str | None
    last_committed_step: int
    extras: dict[str, str | int | float | bool] = field(default_factory=dict)
