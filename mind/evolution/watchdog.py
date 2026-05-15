"""Slow-onset rollback watchdog. Master plan §9 + §17 Faz 7.

After a tournament COMMITs, the engine arms the watchdog with the pre-commit
val_loss and the committed action name. For the next `window_steps` of
training, every time `val_every` ticks the engine calls `check_for_rollback`
with the latest val_loss. If val_loss exceeds `threshold_factor × pre-commit`
for `consecutive_breaches` evals in a row, the watchdog returns a
`RollbackDecision(trigger=True)` and the engine:

  1. Restores the pre-commit checkpoint (model + optimizer + scaler).
  2. Adds the committed action to the blacklist (TTL = blacklist_ttl_steps).
  3. Enters a cooldown that suppresses tournament firing for
     post_rollback_cooldown_steps.

This module is a *pure function over state* — it owns no torch tensors,
no checkpoints, no I/O. The engine wires it in.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

from mind.config import WATCHDOG, WatchdogConfig


@dataclass
class WatchdogState:
    """Tracks the live watch on a recent commit.

    The engine owns one of these. It is `None` when no watch is active
    (engine in STEADY without a recent commit, or after a previous watch
    cleared cleanly).
    """
    pre_commit_val_loss: float
    commit_step: int
    commit_action: str
    consecutive_breaches: int = 0
    last_breach_step: int = -1


@dataclass
class RollbackDecision:
    """Outcome of one `check_for_rollback` call."""
    trigger: bool
    reason: str
    action_to_blacklist: Optional[str] = None
    # When trigger=True, the engine should clear its WatchdogState and start
    # the cooldown. When trigger=False, `consecutive_breaches` may still have
    # been updated — the new state to use is in `new_state`.
    new_state: Optional[WatchdogState] = None


def arm(
    pre_commit_val_loss: float,
    commit_step: int,
    commit_action: str,
) -> WatchdogState:
    """Build a fresh WatchdogState at the moment of COMMIT.

    Called once by the engine right after the tournament absorbs a winner,
    BEFORE the engine transitions back to STEADY.
    """
    return WatchdogState(
        pre_commit_val_loss=float(pre_commit_val_loss),
        commit_step=int(commit_step),
        commit_action=str(commit_action),
        consecutive_breaches=0,
        last_breach_step=-1,
    )


def check_for_rollback(
    state: WatchdogState,
    current_val_loss: float,
    current_step: int,
    cfg: WatchdogConfig = WATCHDOG,
) -> RollbackDecision:
    """Inspect one eval round and decide whether to roll back.

    Contract:
      - If `current_step - state.commit_step >= cfg.window_steps`, the watch
        window expired cleanly. Returns `trigger=False`, `new_state=None`
        so the engine clears the watch.
      - If val_loss > `threshold_factor × pre_commit`: count a breach.
        If breach count reached `consecutive_breaches`: trigger rollback.
      - Otherwise: reset the breach counter (the run recovered).

    `current_val_loss` is expected to be a finite float; the engine filters
    NaN/Inf upstream from `EngineProgress.history`.
    """
    elapsed = current_step - state.commit_step

    # Window expired without a sustained breach → clear the watch.
    if elapsed >= cfg.window_steps:
        return RollbackDecision(
            trigger=False,
            reason=f"window expired ({elapsed} >= {cfg.window_steps} steps)",
            new_state=None,
        )

    threshold = cfg.threshold_factor * state.pre_commit_val_loss
    breached = current_val_loss > threshold

    if not breached:
        # Recovery — reset the streak. The watch continues until the window
        # expires.
        if state.consecutive_breaches > 0:
            new_state = replace(state, consecutive_breaches=0)
        else:
            new_state = state
        return RollbackDecision(
            trigger=False,
            reason=(
                f"val {current_val_loss:.4f} <= {threshold:.4f} "
                f"({cfg.threshold_factor:.2f}× pre-commit); breach streak reset"
            ),
            new_state=new_state,
        )

    # Breach — increment the streak.
    new_breaches = state.consecutive_breaches + 1
    new_state = replace(
        state,
        consecutive_breaches=new_breaches,
        last_breach_step=int(current_step),
    )

    if new_breaches >= cfg.consecutive_breaches:
        return RollbackDecision(
            trigger=True,
            reason=(
                f"val {current_val_loss:.4f} > {threshold:.4f} "
                f"for {new_breaches} consecutive evals → rollback action "
                f"{state.commit_action!r}"
            ),
            action_to_blacklist=state.commit_action,
            new_state=None,    # engine clears state on trigger
        )

    return RollbackDecision(
        trigger=False,
        reason=(
            f"breach {new_breaches}/{cfg.consecutive_breaches} "
            f"(val {current_val_loss:.4f} > {threshold:.4f})"
        ),
        new_state=new_state,
    )


# ---------------------------------------------------------------------------
# Blacklist  (action_name → expiry_step)
# ---------------------------------------------------------------------------


@dataclass
class Blacklist:
    """Action → expiry-step mapping for rolled-back mutations.

    Time-based: an entry is removed automatically when the current training
    step is past its expiry. The sampler reads `current_actions(step)` to
    skip blacklisted actions when building the candidate pool.
    """
    entries: dict[str, int] = field(default_factory=dict)
    # action_name -> expiry_step

    def add(self, action: str, current_step: int, cfg: WatchdogConfig = WATCHDOG) -> None:
        self.entries[action] = int(current_step) + int(cfg.blacklist_ttl_steps)

    def is_blacklisted(self, action: str, current_step: int) -> bool:
        expiry = self.entries.get(action)
        if expiry is None:
            return False
        if current_step >= expiry:
            # Lazy purge: clean up while we're checking anyway.
            del self.entries[action]
            return False
        return True

    def active_at(self, current_step: int) -> set[str]:
        """Set of action names currently blacklisted (also purges expired)."""
        expired = [a for a, e in self.entries.items() if current_step >= e]
        for a in expired:
            del self.entries[a]
        return set(self.entries.keys())

    def to_dict(self) -> dict[str, int]:
        return dict(self.entries)

    @classmethod
    def from_dict(cls, data: dict[str, int]) -> "Blacklist":
        return cls(entries=dict(data))
