"""Tests for the engine state machine (Faz 6)."""
from __future__ import annotations

import pytest

from mind.config import SELECTION
from mind.training.state_machine import (
    PHASES,
    EngineSMState,
    active_commit_cooldown,
    active_micro_cooldown,
    clear_commit_cooldown,
    clear_micro_cooldown,
    record_family_try,
    record_commit_cooldown,
    record_micro_commit,
    record_winner,
    resume_to_steady,
    should_evaluate,
    transition,
)


# ---------------------------------------------------------------------------
# Phase + transitions
# ---------------------------------------------------------------------------


def test_phases_exposed_in_canonical_order():
    assert PHASES == (
        "STEADY", "EVALUATING", "BRANCHING", "SELECTING", "COMMITTING", "SETTLING"
    )


def test_initial_state_is_steady():
    state = EngineSMState()
    assert state.phase == "STEADY"
    assert state.tournament_index == 0
    assert state.recent_winners == []


def test_legal_full_commit_cycle():
    state = EngineSMState()
    for to_phase in ("EVALUATING", "BRANCHING", "SELECTING", "COMMITTING", "SETTLING", "STEADY"):
        transition(state, to_phase)
    assert state.phase == "STEADY"


def test_legal_steady_verdict_cycle():
    """SELECTING → SETTLING shortcut (STEADY verdict skips COMMITTING)."""
    state = EngineSMState()
    transition(state, "EVALUATING")
    transition(state, "BRANCHING")
    transition(state, "SELECTING")
    transition(state, "SETTLING")    # STEADY verdict
    transition(state, "STEADY")
    assert state.phase == "STEADY"


def test_illegal_transition_raises():
    state = EngineSMState()
    with pytest.raises(ValueError, match="illegal SM transition"):
        transition(state, "BRANCHING")     # STEADY can only go to EVALUATING


def test_unknown_phase_rejected():
    state = EngineSMState()
    with pytest.raises(ValueError, match="unknown phase"):
        transition(state, "TRANSCENDING")


def test_steady_self_transition_allowed():
    """Staying in STEADY is fine (engine ticks while not platoed)."""
    state = EngineSMState()
    transition(state, "STEADY")
    assert state.phase == "STEADY"


# ---------------------------------------------------------------------------
# should_evaluate
# ---------------------------------------------------------------------------


def test_should_evaluate_returns_false_outside_steady():
    state = EngineSMState(phase="EVALUATING")
    sig = should_evaluate(state, current_step=5000, history=[], scheduler_phase="stable")
    assert not sig.fired
    assert "not STEADY" in sig.reason


def test_should_evaluate_uses_last_tournament_step():
    """Recent tournament should suppress the next fire even if data says plato."""
    state = EngineSMState(last_tournament_step=4900)
    hist = [{"step": i, "loss": 5.0, "val_loss": 5.0, "lr": 1e-4}
            for i in range(4000, 5000, 100)]
    sig = should_evaluate(state, current_step=5000, history=hist, scheduler_phase="stable")
    assert not sig.fired
    assert "rearm" in sig.reason


# ---------------------------------------------------------------------------
# Winner / family bookkeeping
# ---------------------------------------------------------------------------


def test_record_winner_increments_tournament_index():
    state = EngineSMState()
    record_winner(state, "0.attention.softmax_to_relu2", step=1000)
    assert state.tournament_index == 1
    assert state.last_tournament_step == 1000
    assert state.recent_winners == ["0.attention.softmax_to_relu2"]


def test_record_winner_caps_history():
    state = EngineSMState()
    for i in range(15):
        record_winner(state, f"action_{i}", step=i * 100)
    assert len(state.recent_winners) == 10  # cap
    assert state.recent_winners[-1] == "action_14"


def test_record_winner_handles_steady_verdict():
    state = EngineSMState()
    record_winner(state, None, step=1000)       # STEADY verdict
    assert state.recent_winners == [None]
    assert state.tournament_index == 1


def test_record_family_try_parses_action():
    state = EngineSMState()
    record_family_try(state, "2.attention.softmax_to_relu2")
    record_family_try(state, "3.attention.softmax_to_relu2")
    record_family_try(state, "0.ffn.swiglu_to_geglu")
    assert state.family_try_counts == {
        "attention.relu2": 2,
        "ffn.geglu": 1,
    }


def test_record_family_try_parses_prefixed_actions():
    state = EngineSMState()
    record_family_try(state, "micro:3.kerple_log_p_init.to_-1")
    record_family_try(state, "width:0.ffn.h384_to_h512")
    record_family_try(state, "topology:1.none_to_multi_skip")
    record_family_try(state, "depth_add:after=3")
    record_family_try(state, "dup:layer=2")
    assert state.family_try_counts == {
        "micro.kerple_log_p_init": 1,
        "width.ffn": 1,
        "topology.multi_skip": 1,
        "depth_add": 1,
        "dup": 1,
    }


def test_record_family_try_ignores_none():
    state = EngineSMState()
    record_family_try(state, None)
    assert state.family_try_counts == {}


def test_record_family_try_ignores_malformed_action():
    state = EngineSMState()
    record_family_try(state, "garbage")
    assert state.family_try_counts == {}


def test_micro_commit_cooldown_uses_canonical_action_name():
    state = EngineSMState()
    record_micro_commit(state, "micro:3.kerple_log_p_init.to_-1.0", tournament_index=5)
    assert state.micro_cooldown == {"micro:3.kerple_log_p_init.to_-1": 5}
    assert active_micro_cooldown(state, current_tournament=12, cfg=SELECTION) == {
        "micro:3.kerple_log_p_init.to_-1"
    }
    assert active_micro_cooldown(state, current_tournament=13, cfg=SELECTION) == set()
    assert state.micro_cooldown == {}


def test_clear_micro_cooldown_normalizes_action_name():
    state = EngineSMState()
    record_micro_commit(state, "micro:3.kerple_log_p_init.to_-1", tournament_index=5)
    clear_micro_cooldown(state, "micro:3.kerple_log_p_init.to_-1.0")
    assert state.micro_cooldown == {}


def test_commit_action_cooldown_tracks_any_action():
    state = EngineSMState()
    action = "topology:1.none_to_multi_skip"
    record_commit_cooldown(state, action, tournament_index=7)
    assert active_commit_cooldown(state, current_tournament=14, cfg=SELECTION) == {action}
    assert active_commit_cooldown(state, current_tournament=15, cfg=SELECTION) == set()
    assert state.commit_cooldown == {}


def test_clear_commit_cooldown_removes_rollback_action():
    state = EngineSMState()
    action = "width:0.ffn.h384_to_h512"
    record_commit_cooldown(state, action, tournament_index=2)
    clear_commit_cooldown(state, action)
    assert state.commit_cooldown == {}


# ---------------------------------------------------------------------------
# Checkpoint round-trip
# ---------------------------------------------------------------------------


def test_to_dict_from_dict_round_trip():
    state = EngineSMState(
        phase="SETTLING",
        tournament_index=5,
        last_tournament_step=12345,
        recent_winners=["a", "b", None, "c"],
        family_try_counts={"attention.relu2": 3, "ffn.geglu": 1},
        last_plato_reason="plato: slope -0.001",
    )
    d = state.to_dict()
    restored = EngineSMState.from_dict(d)
    assert restored.phase == state.phase
    assert restored.tournament_index == state.tournament_index
    assert restored.last_tournament_step == state.last_tournament_step
    assert restored.recent_winners == state.recent_winners
    assert restored.family_try_counts == state.family_try_counts
    assert restored.last_plato_reason == state.last_plato_reason


def test_from_dict_handles_missing_keys():
    state = EngineSMState.from_dict({})
    assert state.phase == "STEADY"
    assert state.tournament_index == 0
    assert state.recent_winners == []


def test_resume_to_steady_drops_in_flight():
    state = EngineSMState(phase="BRANCHING", tournament_index=3)
    out = resume_to_steady(state)
    assert out.phase == "STEADY"
    # Tournament counter is preserved — we just lost the in-flight one.
    assert out.tournament_index == 3


# ---------------------------------------------------------------------------
# Faz 7 — watchdog integration
# ---------------------------------------------------------------------------


def test_arm_watchdog_attaches_state():
    from mind.training.state_machine import arm_watchdog
    state = EngineSMState()
    assert state.watchdog is None
    arm_watchdog(state, pre_commit_val_loss=4.8, commit_step=5000,
                 commit_action="0.attention.softmax_to_relu2")
    assert state.watchdog is not None
    assert state.watchdog.pre_commit_val_loss == 4.8
    assert state.watchdog.commit_step == 5000
    assert state.watchdog.commit_action == "0.attention.softmax_to_relu2"


def test_arm_watchdog_no_op_on_none_action():
    """A STEADY verdict has no winner → arm should be a no-op."""
    from mind.training.state_machine import arm_watchdog
    state = EngineSMState()
    arm_watchdog(state, pre_commit_val_loss=4.8, commit_step=5000, commit_action=None)
    assert state.watchdog is None


def test_tick_watchdog_no_watch_returns_none():
    from mind.training.state_machine import tick_watchdog
    state = EngineSMState()
    decision = tick_watchdog(state, current_val_loss=5.0, current_step=1000)
    assert decision is None


def test_tick_watchdog_three_breaches_triggers_rollback():
    from mind.training.state_machine import arm_watchdog, tick_watchdog
    state = EngineSMState()
    arm_watchdog(state, 5.0, commit_step=1000, commit_action="X")
    # Three breaches (val > 1.05 * 5.0 = 5.25)
    for step in (2000, 2100, 2200):
        tick_watchdog(state, current_val_loss=10.0, current_step=step)
    assert state.watchdog is None
    assert "X" in state.blacklist
    assert state.last_rollback_step == 2200


def test_tick_watchdog_recovery_resets_breaches():
    from mind.training.state_machine import arm_watchdog, tick_watchdog
    state = EngineSMState()
    arm_watchdog(state, 5.0, commit_step=1000, commit_action="X")
    tick_watchdog(state, current_val_loss=10.0, current_step=2000)
    tick_watchdog(state, current_val_loss=10.0, current_step=2100)
    assert state.watchdog.consecutive_breaches == 2
    tick_watchdog(state, current_val_loss=5.0, current_step=2200)   # recovery
    assert state.watchdog.consecutive_breaches == 0


def test_active_blacklist_purges_expired():
    from mind.training.state_machine import active_blacklist
    from mind.config import WatchdogConfig
    state = EngineSMState()
    state.blacklist = {"A": 100, "B": 1000}     # A expires at step 100
    cfg = WatchdogConfig(blacklist_ttl_steps=1000)
    active = active_blacklist(state, current_step=500, cfg=cfg)
    assert active == {"B"}
    assert "A" not in state.blacklist     # purged in place


def test_should_evaluate_blocked_during_post_rollback_cooldown():
    from mind.training.state_machine import should_evaluate
    from mind.config import WatchdogConfig
    state = EngineSMState(last_rollback_step=10000)
    cfg = WatchdogConfig(post_rollback_cooldown_steps=5000)
    sig = should_evaluate(state, current_step=12000, history=[],
                          scheduler_phase="stable", watchdog_cfg=cfg)
    assert sig.fired is False
    assert "cooldown" in sig.reason.lower()


def test_should_evaluate_resumes_after_cooldown_expires():
    from mind.training.state_machine import should_evaluate
    from mind.config import WatchdogConfig
    state = EngineSMState(last_rollback_step=10000)
    cfg = WatchdogConfig(post_rollback_cooldown_steps=5000)
    sig = should_evaluate(state, current_step=16000, history=[],
                          scheduler_phase="stable", watchdog_cfg=cfg)
    # May still be False (history empty), but NOT because of cooldown.
    assert "cooldown" not in sig.reason.lower()


def test_state_to_from_dict_preserves_watchdog_and_blacklist():
    from mind.evolution.watchdog import WatchdogState
    state = EngineSMState(
        watchdog=WatchdogState(
            pre_commit_val_loss=4.8, commit_step=5000,
            commit_action="0.attention.softmax_to_relu2",
            consecutive_breaches=2, last_breach_step=6000,
        ),
        blacklist={"0.ffn.swiglu_to_vanilla": 25000},
        last_rollback_step=12345,
        last_watchdog_reason="breach 2/3",
    )
    d = state.to_dict()
    restored = EngineSMState.from_dict(d)
    assert restored.watchdog is not None
    assert restored.watchdog.pre_commit_val_loss == 4.8
    assert restored.watchdog.consecutive_breaches == 2
    assert restored.blacklist == {"0.ffn.swiglu_to_vanilla": 25000}
    assert restored.last_rollback_step == 12345


def test_from_dict_handles_missing_watchdog_keys():
    """Older checkpoints without watchdog fields load cleanly with defaults."""
    state = EngineSMState.from_dict({"phase": "STEADY", "tournament_index": 0})
    assert state.watchdog is None
    assert state.blacklist == {}
    assert state.last_rollback_step == -10**9
