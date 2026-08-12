"""Unit tests for ``TokenFloorGatedTrigger`` (2026-08-12, arm C "v2").

Torch-free: exercises only the wrapper's own round-counting/gating
logic against a fake inner detector, matching this project's Tier 1
(.venv, torch-free) verification tier.
"""
from __future__ import annotations

from token_floor_trigger import TokenFloorGatedTrigger


class _AlwaysGrowInner:
    """Fake inner detector that always says yes -- isolates the floor's
    own gating behavior from the real ratio math."""

    def __init__(self) -> None:
        self.calls = 0
        self.last_trigger = "natural"

    def should_grow(self, *, history):
        self.calls += 1
        return True

    def note_growth_event(self, history_length):
        pass


def test_refuses_below_floor_even_if_inner_says_yes():
    inner = _AlwaysGrowInner()
    trigger = TokenFloorGatedTrigger(
        inner, tokens_per_round=1_000_000, min_tokens_floor=5_000_000
    )
    # Rounds 1..4: 1M..4M tokens, all below the 5M floor -- refused
    # WITHOUT ever consulting the inner detector.
    for _ in range(4):
        assert trigger.should_grow(history=[1.0]) is False
    assert inner.calls == 0, "inner detector must not be consulted below the floor"


def test_admits_once_floor_crossed_and_inner_agrees():
    inner = _AlwaysGrowInner()
    trigger = TokenFloorGatedTrigger(
        inner, tokens_per_round=1_000_000, min_tokens_floor=5_000_000
    )
    for _ in range(4):
        trigger.should_grow(history=[1.0])
    # Round 5: 5M tokens, floor met -- inner is now consulted and fires.
    assert trigger.should_grow(history=[1.0]) is True
    assert inner.calls == 1


def test_note_growth_event_resets_the_round_counter():
    inner = _AlwaysGrowInner()
    trigger = TokenFloorGatedTrigger(
        inner, tokens_per_round=1_000_000, min_tokens_floor=5_000_000
    )
    for _ in range(5):
        trigger.should_grow(history=[1.0])
    assert inner.calls == 1  # fired once, floor met at round 5
    trigger.note_growth_event(history_length=5)
    # Immediately after a reset, back below the floor even though the
    # inner detector would still say yes.
    assert trigger.should_grow(history=[1.0]) is False
    assert inner.calls == 1, "must not consult the inner detector right after reset"


def test_natural_property_falls_through_to_inner_when_inner_has_no_natural():
    inner = _AlwaysGrowInner()
    trigger = TokenFloorGatedTrigger(
        inner, tokens_per_round=1_000_000, min_tokens_floor=5_000_000
    )
    # _AlwaysGrowInner has no `.natural` attribute -- falls through to
    # the inner object itself, mirroring RoundLogger's own documented
    # fallback for a bare RelativeSlowdownDetector.
    assert trigger.natural is inner


def test_natural_property_delegates_when_inner_has_natural():
    class _WithNatural:
        natural = "the-real-detector"
        last_trigger = "natural"

        def should_grow(self, *, history):
            return False

        def note_growth_event(self, history_length):
            pass

    inner = _WithNatural()
    trigger = TokenFloorGatedTrigger(
        inner, tokens_per_round=1_000_000, min_tokens_floor=0
    )
    assert trigger.natural == "the-real-detector"
    assert trigger.last_trigger == "natural"
