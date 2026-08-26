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
    #: Auxiliary per-step observations. Widened from ``dict[str, float]`` to
    #: carry a REASON alongside a number: a measurement that did not happen
    #: has to say why, and encoding that as a float code would put an
    #: undocumented magic number into a dataset meant to outlive the code
    #: that wrote it. Every existing producer passes ``{}``, so nothing that
    #: reads this today sees a different type than it did before.
    extras: dict[str, float | str] = field(default_factory=dict)


@dataclass(frozen=True)
class ClipObservation:
    """What ``clip`` actually saw this call. Observation only; nothing reads
    it to make a decision.

    This exists because ``clip``'s RETURN VALUE is lossy by contract and
    cannot be made otherwise: it returns ``max_norm`` when it clips, so on
    exactly the steps where the gradient was violent the magnitude is
    destroyed. Widening the return type was rejected -- the value feeds a
    control-flow decision in the train loop -- so the measurement is recorded
    here instead, beside the decision rather than inside it.

    ``measured`` is False when the call had nothing to measure. That case is
    distinct from a measured zero and must stay distinct: a step with no
    gradient at all and a step with a genuinely zero gradient are different
    findings about a candidate block.
    """

    measured: bool
    pre_clip_norm: float | None
    clipped: bool | None
    finite: bool | None
    reason: str = ""

    @classmethod
    def unmeasured(cls, reason: str) -> "ClipObservation":
        """A call that had nothing to measure, and why."""
        return cls(
            measured=False,
            pre_clip_norm=None,
            clipped=None,
            finite=None,
            reason=reason,
        )

    @classmethod
    def taken(
        cls,
        *,
        pre_clip_norm: float | None,
        clipped: bool,
        finite: bool,
    ) -> "ClipObservation":
        """A real measurement.

        Constructed HERE rather than at the call site because this is the
        value-object layer, which owns the factories for its own dataclasses
        (plan section 3.9); a business-logic layer assembling one directly is
        the composition the layering gate forbids.
        """
        return cls(
            measured=True,
            pre_clip_norm=pre_clip_norm,
            clipped=clipped,
            finite=finite,
        )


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
