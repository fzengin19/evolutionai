"""Faz 7 unit tests — Slow-Onset Rollback Watchdog (master plan §9).

Coverage:
  - `arm` builds a clean state from commit context.
  - `check_for_rollback` triggers iff `consecutive_breaches` breaches in a row.
  - Recovery breaks the streak.
  - Window expiry clears the watch without trigger.
  - Blacklist add/check/expire/active_at.
  - Serialization round-trip for engine checkpoints.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from mind.config import WATCHDOG, WatchdogConfig
from mind.evolution.watchdog import (
    Blacklist,
    RollbackDecision,
    WatchdogState,
    arm,
    check_for_rollback,
)


# ---------------------------------------------------------------------------
# arm
# ---------------------------------------------------------------------------


def test_arm_builds_fresh_state():
    s = arm(pre_commit_val_loss=4.8, commit_step=5000, commit_action="0.attention.softmax_to_relu2")
    assert s.pre_commit_val_loss == 4.8
    assert s.commit_step == 5000
    assert s.commit_action == "0.attention.softmax_to_relu2"
    assert s.consecutive_breaches == 0
    assert s.last_breach_step == -1


def test_arm_casts_types():
    """Make sure ints/floats are stable even if engine passes numpy scalars."""
    import numpy as np
    s = arm(pre_commit_val_loss=np.float64(5.0), commit_step=np.int64(100), commit_action="x")
    assert isinstance(s.pre_commit_val_loss, float)
    assert isinstance(s.commit_step, int)


# ---------------------------------------------------------------------------
# check_for_rollback — happy paths
# ---------------------------------------------------------------------------


def test_clean_window_no_breach_returns_no_trigger():
    s = arm(5.0, commit_step=1000, commit_action="X")
    # val_loss is fine (5.0 == pre-commit, threshold is 1.05 × 5.0 = 5.25)
    d = check_for_rollback(s, current_val_loss=5.0, current_step=2000)
    assert d.trigger is False
    assert d.new_state is not None
    assert d.new_state.consecutive_breaches == 0


def test_single_breach_does_not_trigger():
    s = arm(5.0, commit_step=1000, commit_action="X")
    d = check_for_rollback(s, current_val_loss=10.0, current_step=2000)
    assert d.trigger is False
    assert d.new_state.consecutive_breaches == 1


def test_three_consecutive_breaches_triggers():
    """Default cfg.consecutive_breaches = 3."""
    s = arm(5.0, commit_step=1000, commit_action="0.attention.softmax_to_relu2")
    # First breach
    d1 = check_for_rollback(s, current_val_loss=10.0, current_step=2000)
    assert d1.trigger is False
    # Second breach
    d2 = check_for_rollback(d1.new_state, current_val_loss=10.0, current_step=2100)
    assert d2.trigger is False
    # Third breach — fires
    d3 = check_for_rollback(d2.new_state, current_val_loss=10.0, current_step=2200)
    assert d3.trigger is True
    assert d3.action_to_blacklist == "0.attention.softmax_to_relu2"
    assert d3.new_state is None     # state cleared on trigger


def test_recovery_resets_breach_streak():
    """Two breaches, then val_loss recovers → streak resets, no trigger on next breach alone."""
    s = arm(5.0, commit_step=1000, commit_action="X")
    s = check_for_rollback(s, 10.0, 2000).new_state   # breach 1
    s = check_for_rollback(s, 10.0, 2100).new_state   # breach 2
    assert s.consecutive_breaches == 2
    # Recovery
    s = check_for_rollback(s, 5.0, 2200).new_state
    assert s.consecutive_breaches == 0
    # New single breach should not trigger because streak was reset
    d = check_for_rollback(s, 10.0, 2300)
    assert d.trigger is False
    assert d.new_state.consecutive_breaches == 1


def test_threshold_factor_exact_boundary_no_breach():
    """At exactly threshold × pre-commit, we do NOT breach (strict > only)."""
    cfg = WatchdogConfig(threshold_factor=1.05)
    s = arm(5.0, commit_step=1000, commit_action="X")
    boundary = 5.0 * 1.05
    d = check_for_rollback(s, current_val_loss=boundary, current_step=2000, cfg=cfg)
    assert d.trigger is False
    assert d.new_state.consecutive_breaches == 0


def test_threshold_factor_just_over_breaches():
    cfg = WatchdogConfig(threshold_factor=1.05)
    s = arm(5.0, commit_step=1000, commit_action="X")
    d = check_for_rollback(s, current_val_loss=5.0 * 1.05 + 0.001, current_step=2000, cfg=cfg)
    assert d.trigger is False                # one breach, not 3
    assert d.new_state.consecutive_breaches == 1


# ---------------------------------------------------------------------------
# check_for_rollback — window expiry
# ---------------------------------------------------------------------------


def test_window_expiry_clears_watch_without_trigger():
    cfg = WatchdogConfig(window_steps=8000)
    s = arm(5.0, commit_step=1000, commit_action="X")
    # 9000 steps post-commit → window expired
    d = check_for_rollback(s, current_val_loss=10.0, current_step=10001, cfg=cfg)
    assert d.trigger is False
    assert d.new_state is None     # signals engine to clear watch
    assert "window expired" in d.reason.lower()


def test_window_expiry_exact_boundary_clears():
    """At elapsed = window_steps exactly, window has expired."""
    cfg = WatchdogConfig(window_steps=8000)
    s = arm(5.0, commit_step=1000, commit_action="X")
    d = check_for_rollback(s, 10.0, current_step=1000 + 8000, cfg=cfg)
    assert d.trigger is False
    assert d.new_state is None


def test_window_one_step_before_expiry_still_counts_breaches():
    cfg = WatchdogConfig(window_steps=8000, consecutive_breaches=3)
    s = arm(5.0, commit_step=1000, commit_action="X")
    # elapsed = 7999, still inside window
    d = check_for_rollback(s, 10.0, current_step=8999, cfg=cfg)
    assert d.trigger is False
    assert d.new_state is not None
    assert d.new_state.consecutive_breaches == 1


# ---------------------------------------------------------------------------
# check_for_rollback — config overrides
# ---------------------------------------------------------------------------


def test_custom_consecutive_breaches_count():
    """With cfg.consecutive_breaches=1, a single breach triggers immediately."""
    cfg = WatchdogConfig(consecutive_breaches=1)
    s = arm(5.0, commit_step=1000, commit_action="X")
    d = check_for_rollback(s, 10.0, 2000, cfg=cfg)
    assert d.trigger is True


def test_custom_threshold_factor_strict():
    """Tight threshold (1.01) triggers on tiny regression."""
    cfg = WatchdogConfig(threshold_factor=1.01, consecutive_breaches=1)
    s = arm(5.0, commit_step=1000, commit_action="X")
    d = check_for_rollback(s, current_val_loss=5.06, current_step=2000, cfg=cfg)
    assert d.trigger is True   # 5.06 > 5.05


# ---------------------------------------------------------------------------
# Blacklist
# ---------------------------------------------------------------------------


def test_blacklist_add_and_check():
    bl = Blacklist()
    bl.add("0.attention.softmax_to_relu2", current_step=1000)
    assert bl.is_blacklisted("0.attention.softmax_to_relu2", current_step=2000)
    assert not bl.is_blacklisted("0.attention.softmax_to_relu2", current_step=999999)


def test_blacklist_expiry_purges():
    cfg = WatchdogConfig(blacklist_ttl_steps=5000)
    bl = Blacklist()
    bl.add("X", current_step=1000, cfg=cfg)
    # Inside TTL
    assert bl.is_blacklisted("X", current_step=5000)
    # After TTL — purged on next check
    assert not bl.is_blacklisted("X", current_step=6001)
    assert "X" not in bl.entries     # lazy-purge actually removed it


def test_blacklist_active_at_returns_live_set():
    bl = Blacklist()
    bl.add("A", 1000)
    bl.add("B", 2000)
    bl.add("C", 3000)
    # All still active around step 5000
    live = bl.active_at(5000)
    assert live == {"A", "B", "C"}


def test_blacklist_active_at_purges_expired_in_bulk():
    cfg = WatchdogConfig(blacklist_ttl_steps=5000)
    bl = Blacklist()
    bl.add("A", 1000, cfg=cfg)   # expires step 6000
    bl.add("B", 5000, cfg=cfg)   # expires step 10000
    # At step 8000 only B should be active.
    live = bl.active_at(8000)
    assert live == {"B"}
    assert "A" not in bl.entries
    assert "B" in bl.entries


def test_blacklist_unknown_action_not_blacklisted():
    bl = Blacklist()
    assert not bl.is_blacklisted("never_added", current_step=1000)


def test_blacklist_round_trip_serialization():
    """Engine checkpoints persist the blacklist; round-trip must preserve it."""
    bl = Blacklist()
    bl.add("A", 100)
    bl.add("B", 200)
    data = bl.to_dict()
    bl2 = Blacklist.from_dict(data)
    assert bl2.entries == bl.entries
    # Independent copies
    bl2.add("C", 300)
    assert "C" not in bl.entries


def test_blacklist_re_add_extends_ttl():
    """If an action is re-added (e.g. rolled back twice), TTL resets."""
    cfg = WatchdogConfig(blacklist_ttl_steps=1000)
    bl = Blacklist()
    bl.add("X", 100, cfg=cfg)        # expires at 1100
    assert bl.entries["X"] == 1100
    bl.add("X", 500, cfg=cfg)        # re-added at step 500
    assert bl.entries["X"] == 1500   # new expiry


# ---------------------------------------------------------------------------
# Integration: arm → multi-step watch → trigger
# ---------------------------------------------------------------------------


def test_arm_to_trigger_realistic_sequence():
    """A realistic watchdog scenario: commit, two clean evals, then 3 breaches."""
    state = arm(pre_commit_val_loss=4.8, commit_step=5000, commit_action="2.ffn.swiglu_to_geglu")

    # Clean evals at step 5500, 6000
    for step in (5500, 6000):
        d = check_for_rollback(state, current_val_loss=4.7, current_step=step)
        assert not d.trigger
        state = d.new_state

    # Slow regression starts at step 6500
    for step in (6500, 7000):
        d = check_for_rollback(state, current_val_loss=5.2, current_step=step)
        assert not d.trigger
        state = d.new_state
    assert state.consecutive_breaches == 2

    # Third breach triggers
    d = check_for_rollback(state, current_val_loss=5.2, current_step=7500)
    assert d.trigger is True
    assert d.action_to_blacklist == "2.ffn.swiglu_to_geglu"
    assert d.new_state is None


def test_arm_to_clean_window_expiry():
    """Watchdog watches 8000 steps, sees only occasional small breaches but no streak → clears."""
    cfg = WatchdogConfig(window_steps=8000, consecutive_breaches=3, threshold_factor=1.05)
    state = arm(pre_commit_val_loss=5.0, commit_step=1000, commit_action="X")

    # Single breach
    state = check_for_rollback(state, 5.3, 2000, cfg=cfg).new_state
    # Recovery (resets streak)
    state = check_for_rollback(state, 4.9, 3000, cfg=cfg).new_state
    # Another single breach
    state = check_for_rollback(state, 5.3, 5000, cfg=cfg).new_state
    # Recovery
    state = check_for_rollback(state, 4.8, 7000, cfg=cfg).new_state
    # Window expires
    d = check_for_rollback(state, 5.3, 9001, cfg=cfg)
    assert d.trigger is False
    assert d.new_state is None
    assert "window expired" in d.reason.lower()


# ---------------------------------------------------------------------------
# Config sanity
# ---------------------------------------------------------------------------


def test_default_watchdog_config_matches_master_plan_section_9():
    """Master plan §9: 8K window, 1.05× threshold, 3 consecutive, 20K blacklist."""
    assert WATCHDOG.window_steps == 8000
    assert WATCHDOG.threshold_factor == 1.05
    assert WATCHDOG.consecutive_breaches == 3
    assert WATCHDOG.blacklist_ttl_steps == 20000
    assert WATCHDOG.post_rollback_cooldown_steps == 10000
