"""Engine state machine (Faz 6).

Six phases the training loop cycles through:

  STEADY      — vanilla training (the engine's resting state)
  EVALUATING  — plato detected; pause main loop, capture snapshot, sample
  BRANCHING   — apply each candidate's atom-swap and run its probe
  SELECTING   — composite + Pareto + CI; pick winner or STEADY
  COMMITTING  — absorb winner, rebuild main optim, append arena_log
  SETTLING    — quiet window after commit; rearm plato detector

Transitions are explicit + validated. The pure SM logic lives here; the
in-loop integration (engine.py) calls `tick(...)` at log_every cadence.

Deviation from master plan §12: master plan implies a `sm_lock` and a
separate SM thread. We use **in-loop polling** (advisor recommendation) —
simpler, no race conditions. The train loop owns the model; the SM is
function calls inside that loop, not a parallel thread.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mind.config as _config
from mind.config import SignalsConfig, WATCHDOG, SelectionConfig, WatchdogConfig
from mind.evolution.action_utils import action_family
from mind.evolution.watchdog import (
    Blacklist,
    RollbackDecision,
    WatchdogState,
    arm as _arm_watchdog,
    check_for_rollback,
)
from mind.signals.monitors import PlatoSignal, detect_plato


# Canonical phase order. Anything not in this tuple is invalid.
PHASES: tuple[str, ...] = (
    "STEADY",
    "EVALUATING",
    "BRANCHING",
    "SELECTING",
    "COMMITTING",
    "SETTLING",
)


# Allowed transitions. The key is the FROM phase, the value is the SET of TO
# phases legal from there. Any other transition raises.
_ALLOWED: dict[str, set[str]] = {
    "STEADY":     {"STEADY", "EVALUATING"},
    "EVALUATING": {"BRANCHING"},
    "BRANCHING":  {"SELECTING"},
    "SELECTING":  {"COMMITTING", "SETTLING"},   # COMMIT vs STEADY-verdict
    "COMMITTING": {"SETTLING"},
    "SETTLING":   {"STEADY"},
}


@dataclass
class EngineSMState:
    """Mutable runtime state of the SM. Serialized into checkpoints."""
    phase: str = "STEADY"
    tournament_index: int = 0
    last_tournament_step: int = -10**9
    recent_winners: list[str | None] = field(default_factory=list)
    family_try_counts: dict[str, int] = field(default_factory=dict)
    micro_cooldown: dict[str, int] = field(default_factory=dict)
    commit_cooldown: dict[str, int] = field(default_factory=dict)
    last_plato_reason: str = ""

    # Faz 7 watchdog state. `watchdog` is None outside the post-commit watch
    # window. `blacklist` maps action_name → expiry_step (set/cleared by
    # the watchdog when it triggers a rollback). `last_rollback_step`
    # gates new tournaments during the post-rollback cooldown.
    watchdog: WatchdogState | None = None
    blacklist: dict[str, int] = field(default_factory=dict)
    last_rollback_step: int = -10**9
    last_watchdog_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "tournament_index": self.tournament_index,
            "last_tournament_step": self.last_tournament_step,
            "recent_winners": list(self.recent_winners),
            "family_try_counts": dict(self.family_try_counts),
            "micro_cooldown": dict(self.micro_cooldown),
            "commit_cooldown": dict(self.commit_cooldown),
            "last_plato_reason": self.last_plato_reason,
            "watchdog": None if self.watchdog is None else {
                "pre_commit_val_loss": self.watchdog.pre_commit_val_loss,
                "commit_step": self.watchdog.commit_step,
                "commit_action": self.watchdog.commit_action,
                "consecutive_breaches": self.watchdog.consecutive_breaches,
                "last_breach_step": self.watchdog.last_breach_step,
            },
            "blacklist": dict(self.blacklist),
            "last_rollback_step": self.last_rollback_step,
            "last_watchdog_reason": self.last_watchdog_reason,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EngineSMState":
        wd_dict = d.get("watchdog")
        wd = None
        if wd_dict is not None:
            wd = WatchdogState(
                pre_commit_val_loss=float(wd_dict["pre_commit_val_loss"]),
                commit_step=int(wd_dict["commit_step"]),
                commit_action=str(wd_dict["commit_action"]),
                consecutive_breaches=int(wd_dict.get("consecutive_breaches", 0)),
                last_breach_step=int(wd_dict.get("last_breach_step", -1)),
            )
        return cls(
            phase=d.get("phase", "STEADY"),
            tournament_index=int(d.get("tournament_index", 0)),
            last_tournament_step=int(d.get("last_tournament_step", -10**9)),
            recent_winners=list(d.get("recent_winners", [])),
            family_try_counts=dict(d.get("family_try_counts", {})),
            micro_cooldown={
                str(k): int(v)
                for k, v in dict(d.get("micro_cooldown", {})).items()
            },
            commit_cooldown={
                str(k): int(v)
                for k, v in dict(d.get("commit_cooldown", {})).items()
            },
            last_plato_reason=d.get("last_plato_reason", ""),
            watchdog=wd,
            blacklist=dict(d.get("blacklist", {})),
            last_rollback_step=int(d.get("last_rollback_step", -10**9)),
            last_watchdog_reason=d.get("last_watchdog_reason", ""),
        )


def transition(state: EngineSMState, to_phase: str) -> None:
    """Mutate state.phase, validating the move."""
    if to_phase not in PHASES:
        raise ValueError(f"unknown phase {to_phase!r}; valid: {PHASES}")
    if to_phase not in _ALLOWED[state.phase]:
        raise ValueError(
            f"illegal SM transition {state.phase} → {to_phase}; "
            f"allowed: {sorted(_ALLOWED[state.phase])}"
        )
    state.phase = to_phase


def should_evaluate(
    state: EngineSMState,
    *,
    current_step: int,
    history: list[dict],
    scheduler_phase: str,
    cfg: SignalsConfig | None = None,
    watchdog_cfg: WatchdogConfig = WATCHDOG,
) -> PlatoSignal:
    """Ask whether a tournament should fire now. Only consulted in STEADY.

    Suppresses firing during the post-rollback cooldown window so the
    engine has time to stabilise after an undone commit.
    """
    if cfg is None:
        cfg = _config.SIGNALS
    if state.phase != "STEADY":
        return PlatoSignal(False, f"SM phase {state.phase}, not STEADY")
    cooldown_remaining = (
        state.last_rollback_step + watchdog_cfg.post_rollback_cooldown_steps - current_step
    )
    if cooldown_remaining > 0:
        return PlatoSignal(
            False,
            f"post-rollback cooldown: {cooldown_remaining} steps remaining",
        )
    return detect_plato(
        history,
        current_step=current_step,
        scheduler_phase=scheduler_phase,
        last_tournament_step=state.last_tournament_step,
        cfg=cfg,
    )


def arm_watchdog(
    state: EngineSMState,
    pre_commit_val_loss: float,
    commit_step: int,
    commit_action: str,
) -> None:
    """Engage the watchdog right after COMMIT. Called from engine.py.

    No-op if `commit_action` is None (verdict was STEADY, nothing to watch).
    """
    if commit_action is None:
        return
    state.watchdog = _arm_watchdog(
        pre_commit_val_loss=pre_commit_val_loss,
        commit_step=commit_step,
        commit_action=commit_action,
    )
    state.last_watchdog_reason = f"armed: action={commit_action} pre_val={pre_commit_val_loss:.4f}"


def tick_watchdog(
    state: EngineSMState,
    *,
    current_val_loss: float,
    current_step: int,
    cfg: WatchdogConfig = WATCHDOG,
) -> RollbackDecision | None:
    """Run one watchdog check. Returns None if no watch active.

    Engine calls this at val_every cadence (only when a new finite val_loss
    is available). On trigger, the engine must perform the actual model
    rollback — this function only updates `state` (clears `watchdog`, adds
    to blacklist, records `last_rollback_step`).
    """
    if state.watchdog is None:
        return None
    decision = check_for_rollback(
        state.watchdog,
        current_val_loss=current_val_loss,
        current_step=current_step,
        cfg=cfg,
    )
    state.last_watchdog_reason = decision.reason
    if decision.trigger:
        bl = Blacklist.from_dict(state.blacklist)
        bl.add(decision.action_to_blacklist, current_step, cfg=cfg)
        state.blacklist = bl.to_dict()
        clear_micro_cooldown(state, decision.action_to_blacklist)
        clear_commit_cooldown(state, decision.action_to_blacklist)
        state.last_rollback_step = current_step
        state.watchdog = None
    else:
        # If new_state is None the window expired cleanly → clear watch.
        # Otherwise keep tracking with updated breach count.
        state.watchdog = decision.new_state
    return decision


def active_blacklist(
    state: EngineSMState,
    current_step: int,
    cfg: WatchdogConfig = WATCHDOG,
) -> set[str]:
    """Current set of blacklisted actions, auto-purges expired entries."""
    bl = Blacklist.from_dict(state.blacklist)
    active = bl.active_at(current_step)
    # Persist back the purged map so the state stays clean over time.
    state.blacklist = bl.to_dict()
    return active


def active_micro_cooldown(
    state: EngineSMState,
    current_tournament: int,
    cfg: SelectionConfig,
) -> set[str]:
    """Exact micro actions still inside their post-commit cooldown window."""
    ttl = int(cfg.micro_commit_cooldown_tournaments)
    if ttl <= 0:
        state.micro_cooldown = {}
        return set()

    active: set[str] = set()
    for action, commit_tournament in list(state.micro_cooldown.items()):
        age = int(current_tournament) - int(commit_tournament)
        if age < ttl:
            active.add(action)
        else:
            del state.micro_cooldown[action]
    return active


def active_commit_cooldown(
    state: EngineSMState,
    current_tournament: int,
    cfg: SelectionConfig,
) -> set[str]:
    """Exact committed actions still inside their post-commit cooldown."""
    ttl = int(cfg.commit_action_cooldown_tournaments)
    if ttl <= 0:
        state.commit_cooldown = {}
        return set()

    active: set[str] = set()
    for action, commit_tournament in list(state.commit_cooldown.items()):
        age = int(current_tournament) - int(commit_tournament)
        if age < ttl:
            active.add(action)
        else:
            del state.commit_cooldown[action]
    return active


def record_winner(state: EngineSMState, action: str | None, step: int) -> None:
    """Bookkeeping after a tournament — used by anti-stag + sampler memory."""
    state.recent_winners.append(action)
    # Cap memory — sampler only ever reads last 5 (sampling.py contract).
    state.recent_winners = state.recent_winners[-10:]
    state.last_tournament_step = step
    state.tournament_index += 1


def record_family_try(state: EngineSMState, action: str | None) -> None:
    """Increment family try counter (used by exploration bonus)."""
    if not action:
        return
    fam = action_family(action)
    if fam is None:
        return
    state.family_try_counts[fam] = state.family_try_counts.get(fam, 0) + 1


def record_micro_commit(
    state: EngineSMState,
    action: str | None,
    tournament_index: int,
) -> None:
    """Start cooldown for a committed micro action."""
    normalized = _normalize_micro_action(action)
    if normalized is None:
        return
    state.micro_cooldown[normalized] = int(tournament_index)


def record_commit_cooldown(
    state: EngineSMState,
    action: str | None,
    tournament_index: int,
) -> None:
    """Start exact-action cooldown for any committed mutation."""
    if not action:
        return
    state.commit_cooldown[str(action)] = int(tournament_index)
    record_micro_commit(state, action, tournament_index)


def clear_micro_cooldown(state: EngineSMState, action: str | None) -> None:
    """Remove a micro action from cooldown, used when its commit rolls back."""
    normalized = _normalize_micro_action(action)
    if normalized is None:
        return
    state.micro_cooldown.pop(normalized, None)


def clear_commit_cooldown(state: EngineSMState, action: str | None) -> None:
    if not action:
        return
    state.commit_cooldown.pop(str(action), None)


def _normalize_micro_action(action: str | None) -> str | None:
    if not action or not action.startswith("micro:"):
        return None
    try:
        from mind.mutations.micro import MicroMutation
        return MicroMutation.parse(action).action_name
    except (TypeError, ValueError):
        return None


def resume_to_steady(state: EngineSMState) -> EngineSMState:
    """Force phase=STEADY on checkpoint resume. Any in-flight tournament is
    discarded — cleaner than trying to pick up a probe mid-step."""
    state.phase = "STEADY"
    return state
