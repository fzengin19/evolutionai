"""SkyLadder sequence-length ramp. Master plan §10 + Faz 9.

V0 starts at max_seq_len=256 and ramps in four levels:
  L0 = 256   (V0 initial)
  L1 = 512   (fires after L0 plato + 5 commits)
  L2 = 1024  (fires after L1 plato + 5 commits)
  L3 = 2048  (fires after L2 plato + long-context bottleneck signal)

The ramp is a **physical buffer transition** — position modules rebuild
their attention buffers at the new max_seq_len. The model can then accept
training batches with longer sequences without crashing.

Hard contract: **never ramp during an active tournament.** The freeze window
guarantees a controlled experiment; reallocating buffers mid-tournament
would change one candidate's seq length partway through the probe and
invalidate the comparison. The engine checks `sm_state.phase == "STEADY"`
before calling `try_ramp`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mind.model.position.base import PositionModule


# ---------------------------------------------------------------------------
# Level specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SkyLadderLevel:
    """One rung of the SkyLadder. `index` is the L-number (0..3)."""
    index: int
    max_seq_len: int
    commits_to_unlock_next: int
    """How many commits at this level before the next L becomes eligible."""


LEVELS: tuple[SkyLadderLevel, ...] = (
    SkyLadderLevel(index=0, max_seq_len=256,  commits_to_unlock_next=5),
    SkyLadderLevel(index=1, max_seq_len=512,  commits_to_unlock_next=5),
    SkyLadderLevel(index=2, max_seq_len=1024, commits_to_unlock_next=5),
    SkyLadderLevel(index=3, max_seq_len=2048, commits_to_unlock_next=0),  # terminal
)


# ---------------------------------------------------------------------------
# Live state
# ---------------------------------------------------------------------------


@dataclass
class SkyLadderState:
    """Persistent SkyLadder progress, serialized into engine checkpoints."""
    current_level: int = 0
    commits_at_level: int = 0
    """Number of tournament commits accumulated since entering current_level."""
    last_ramp_step: int = -10**9

    def level(self) -> SkyLadderLevel:
        return LEVELS[self.current_level]

    @property
    def max_seq_len(self) -> int:
        return self.level().max_seq_len

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_level": self.current_level,
            "commits_at_level": self.commits_at_level,
            "last_ramp_step": self.last_ramp_step,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SkyLadderState":
        return cls(
            current_level=int(d.get("current_level", 0)),
            commits_at_level=int(d.get("commits_at_level", 0)),
            last_ramp_step=int(d.get("last_ramp_step", -10**9)),
        )


@dataclass(frozen=True)
class RampDecision:
    """Result of `should_ramp_now`."""
    ramp: bool
    reason: str
    to_level: int | None = None
    to_max_seq_len: int | None = None


# ---------------------------------------------------------------------------
# Decision logic
# ---------------------------------------------------------------------------


def should_ramp_now(
    state: SkyLadderState,
    *,
    plato_detected: bool,
    tournament_active: bool,
    current_step: int,
    long_context_bottleneck: bool = False,
    min_steps_between_ramps: int = 2000,
) -> RampDecision:
    """Pure decision: should SkyLadder ramp to the next level right now?

    Rules (master plan §10):
      - Already at terminal level L3 → never ramp.
      - `tournament_active` → never ramp (freeze contract).
      - Need `commits_to_unlock_next` accumulated at current level + plato.
      - L2 → L3 also requires `long_context_bottleneck` signal.
      - Enforce a minimum step gap between ramps so we don't ramp twice in
        rapid succession on noisy plato detections.
    """
    cur = state.level()

    if cur.index >= len(LEVELS) - 1:
        return RampDecision(False, f"already at terminal L{cur.index}")
    if tournament_active:
        return RampDecision(False, "tournament active; freeze in effect")
    if not plato_detected:
        return RampDecision(False, "no plato signal")
    if state.commits_at_level < cur.commits_to_unlock_next:
        return RampDecision(
            False,
            f"need {cur.commits_to_unlock_next} commits at L{cur.index}, "
            f"have {state.commits_at_level}",
        )
    if current_step - state.last_ramp_step < min_steps_between_ramps:
        return RampDecision(
            False,
            f"min-gap unsatisfied: {current_step - state.last_ramp_step} "
            f"< {min_steps_between_ramps} since last ramp",
        )

    next_level = LEVELS[cur.index + 1]

    # L2 → L3 needs the long-context bottleneck signal too.
    if cur.index == 2 and not long_context_bottleneck:
        return RampDecision(
            False,
            "L2→L3 needs long-context bottleneck signal",
            to_level=next_level.index,
            to_max_seq_len=next_level.max_seq_len,
        )

    return RampDecision(
        ramp=True,
        reason=f"L{cur.index} → L{next_level.index} "
               f"(seq {cur.max_seq_len} → {next_level.max_seq_len})",
        to_level=next_level.index,
        to_max_seq_len=next_level.max_seq_len,
    )


# ---------------------------------------------------------------------------
# Buffer reallocation
# ---------------------------------------------------------------------------


def reallocate_buffers(model, new_max_seq_len: int) -> dict[str, int]:
    """Walk the model, reallocate every PositionModule's seq buffers.

    Returns a summary `{layer_idx: new_max_seq_len}` for logging. The model
    is mutated in place. Other module types (attention, ffn, norm) don't
    hold seq-shaped persistent state — their work is per-batch.
    """
    new_max_seq_len = int(new_max_seq_len)
    summary: dict[str, int] = {}
    blocks = getattr(model, "blocks", [])
    for i, blk in enumerate(blocks):
        # MaskedBlock wraps a Block; reallocate both branches if both exist
        # (in case the watchdog hasn't cleared a still-active masked block).
        for tag, target in (("base", getattr(blk, "base", None)),
                            ("new", getattr(blk, "new", None)),
                            ("active", blk if not hasattr(blk, "new") else None)):
            if target is None:
                continue
            pos = getattr(target, "pos", None)
            if isinstance(pos, PositionModule):
                pos.reallocate(new_max_seq_len)
                summary[f"layer{i}.{tag}"] = new_max_seq_len
    return summary


def apply_ramp(
    state: SkyLadderState,
    model,
    *,
    current_step: int,
    decision: RampDecision,
) -> dict[str, Any]:
    """Mutate `state` and reallocate the model's seq buffers in one call.

    The engine calls this only when `decision.ramp` is True. Returns a
    structured event for arena_log / UI surfacing.
    """
    if not decision.ramp or decision.to_level is None:
        raise ValueError("apply_ramp called on a non-ramp decision")
    summary = reallocate_buffers(model, decision.to_max_seq_len)
    state.current_level = decision.to_level
    state.commits_at_level = 0      # reset counter for the new level
    state.last_ramp_step = int(current_step)
    return {
        "event": "skyladder_ramp",
        "step": current_step,
        "to_level": decision.to_level,
        "to_max_seq_len": decision.to_max_seq_len,
        "modules_reallocated": summary,
        "reason": decision.reason,
    }
