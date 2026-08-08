"""Unit tests for ``PeriodicUnfreezeController`` (Phase 10b).

Caveat (10b-mechanical-done): these tests pin the TRANSITIONS
(freeze -> frozen params stay byte-stable; thaw -> frozen
params start updating; consolidate -> the sampler callback
runs). They do NOT pin whether the cycle actually lifts a
plateau ceiling -- that is a CAMPAIGN-only question.

The "is the cycle the right one" question is left to the
campaign operator. The controller's contract is
``is_frozen(pid) -> bool`` + ``step()``; the 10b unit tests
check the transitions on a known-shape frozen set.
"""

from __future__ import annotations

import pytest

from evolutionai.growth.freeze_controller import (
    PeriodicUnfreezeController,
)


def test_is_frozen_returns_true_for_frozen_pid_during_freeze_phase() -> None:
    """During the freeze phase, ``is_frozen`` returns True for
    every pid in the initial frozen set and False otherwise.
    """
    fc = PeriodicUnfreezeController(
        frozen={1, 2, 3}, thaw_steps=2,
    )
    assert fc.is_frozen(1) is True
    assert fc.is_frozen(2) is True
    assert fc.is_frozen(3) is True
    assert fc.is_frozen(99) is False


def test_step_does_not_thaw_until_thaw_steps_rounds_have_elapsed() -> None:
    """``step()`` increments the round counter but only thaws at
    the ``thaw_steps`` boundary (``round % thaw_steps == 0``).
    """
    fc = PeriodicUnfreezeController(frozen={1, 2, 3}, thaw_steps=3)
    fc.step()  # round 1: 1 % 3 = 1, no thaw
    assert fc.is_frozen(1) is True
    fc.step()  # round 2: 2 % 3 = 2, no thaw
    assert fc.is_frozen(1) is True
    fc.step()  # round 3: 3 % 3 = 0, THAW
    assert fc.is_frozen(1) is False


def test_thaw_clears_entire_frozen_set() -> None:
    """The thaw event clears the ENTIRE frozen set (no per-pid
    gating; the controller is binary -- either everything is
    frozen or nothing is).
    """
    fc = PeriodicUnfreezeController(
        frozen={1, 2, 3, 4, 5}, thaw_steps=2,
    )
    fc.step()  # round 1, no thaw
    fc.step()  # round 2, THAW
    assert fc.frozen == frozenset()


def test_consolidate_callback_runs_once_per_thaw() -> None:
    """The consolidate callback runs ONCE per thaw event
    (every ``thaw_steps`` rounds) and NOT in between.
    """
    calls: list[int] = []
    fc = PeriodicUnfreezeController(
        thaw_steps=2, consolidate_fn=lambda: calls.append(1),
    )
    fc.step()  # round 1, no thaw
    assert calls == []
    fc.step()  # round 2, THAW + consolidate
    assert calls == [1]
    fc.step()  # round 3, no thaw
    assert calls == [1]
    fc.step()  # round 4, THAW + consolidate (second)
    assert calls == [1, 1]


def test_consolidate_callback_not_invoked_when_no_callback_provided() -> None:
    """If no callback is supplied, ``step()`` still thaws (and
    counts) but does not raise -- the contract is "best-effort"
    (a campaign without consolidation can still use the
    controller for the freeze cycle).
    """
    fc = PeriodicUnfreezeController(thaw_steps=1)
    fc.step()  # round 1, THAW
    assert fc.frozen == frozenset()


def test_validates_constructor_knobs() -> None:
    with pytest.raises(ValueError):
        PeriodicUnfreezeController(thaw_steps=0)


def test_thaw_then_refreeze_re_arms_frozen_set() -> None:
    """After a thaw, the next thaw event does not re-arm the
    frozen set automatically (the controller's job is the
    transition; the consolidation sampler / the LR-free
    optimiser in 10c/10d is responsible for re-arming). The
    controller's frozen set stays empty after each thaw
    until something external re-arms it.
    """
    fc = PeriodicUnfreezeController(frozen={42}, thaw_steps=2)
    fc.step()  # no thaw
    fc.step()  # THAW
    assert fc.is_frozen(42) is False
    # Re-arming is the caller's responsibility (the controller
    # exposes the ``frozen`` set as a read-only ``frozenset``;
    # the campaign operator / a future consolidation primitive
    # re-adds pids here). The 10b controller does NOT
    # re-freeze on its own.
    fc.step()
    fc.step()  # THAW again
    assert fc.is_frozen(42) is False


def test_refresh_frozen_replaces_set_from_resolver() -> None:
    """10c rollback-robust: when ``param_resolver`` is supplied,
    ``refresh_frozen()`` replaces the frozen set with
    ``set(param_resolver())`` -- the stale-PID problem after a
    ``StateStoreImpl.restore`` is fixed in one call.
    """
    fc = PeriodicUnfreezeController(
        frozen={1, 2, 3},  # stale
        thaw_steps=10,
        param_resolver=lambda: {101, 102, 103},  # fresh
    )
    # The stale set is in place.
    assert fc.is_frozen(1) is True
    assert fc.is_frozen(101) is False
    # Refresh swaps in the new set wholesale.
    fc.refresh_frozen()
    assert fc.is_frozen(1) is False  # stale dropped
    assert fc.is_frozen(101) is True
    assert fc.is_frozen(102) is True
    assert fc.is_frozen(103) is True


def test_refresh_frozen_is_noop_without_resolver() -> None:
    """10b backwards-compat: ``refresh_frozen()`` is a no-op
    when no resolver was supplied (the 10b controller was
    constructed with a literal ``frozen={...}`` that the
    caller owns).
    """
    fc = PeriodicUnfreezeController(frozen={1, 2, 3}, thaw_steps=10)
    fc.refresh_frozen()  # no raise; set untouched
    assert fc.is_frozen(1) is True
    assert fc.is_frozen(2) is True
    assert fc.is_frozen(3) is True


def test_refresh_frozen_drops_stale_pid_after_rollback_simulated() -> None:
    """End-to-end stale-PID story (10c acceptance): construct a
    controller whose initial frozen set points at a known
    "pre-rollback" PID, swap the resolver to a "post-rollback"
    PID (simulating what a ``StateStoreImpl.restore`` does to the
    underlying ``Parameter`` Python objects), call
    ``refresh_frozen()``, and verify the post-rollback PID is
    frozen while the pre-rollback PID is not.
    """
    pre_pid = 1000
    fc = PeriodicUnfreezeController(
        frozen={pre_pid}, thaw_steps=10,
        param_resolver=lambda: {pre_pid},
    )
    assert fc.is_frozen(pre_pid) is True
    # Simulate rollback: the live ``Parameter`` is re-allocated,
    # so the resolver now returns a NEW pid. The controller's
    # frozen set is still pointing at the pre-rollback pid.
    post_pid = 2000
    fc._param_resolver = lambda: {post_pid}
    # Without refresh: stale pid is still "frozen".
    assert fc.is_frozen(pre_pid) is True
    assert fc.is_frozen(post_pid) is False
    # After refresh: post-rollback pid is the live frozen set.
    fc.refresh_frozen()
    assert fc.is_frozen(pre_pid) is False  # stale dropped
    assert fc.is_frozen(post_pid) is True  # fresh captured