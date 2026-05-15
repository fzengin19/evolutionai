"""Tests for the 1+2+1+1 candidate sampler (Faz 5)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mind.config import SELECTION
from mind.evolution.sampling import Candidate, sample_candidates


POOL = [
    "0.attention.softmax_to_relu2",
    "0.attention.softmax_to_sigmoid",
    "0.attention.softmax_to_differential",
    "0.position.kerple_to_rope",
    "0.position.kerple_to_nope",
    "0.ffn.swiglu_to_geglu",
    "1.attention.softmax_to_relu2",
    "1.position.kerple_to_rope",
    "2.ffn.swiglu_to_vanilla",
]


def _winner_row(tid: int, action: str | None, is_winner: bool, composite: float | None = 0.0) -> dict:
    return {
        "tournament_id": tid,
        "action": action,
        "is_winner": is_winner,
        "composite_score": composite,
    }


def test_cold_start_only_uniform_and_no_op():
    rng = np.random.default_rng(0)
    cands = sample_candidates(POOL, recent_rows=[], rng=rng)
    assert len(cands) == SELECTION.candidates_per_tournament
    assert cands[0].is_no_op
    # No history → every non-no_op slot is filled by uniform-ish fallback.
    for c in cands[1:]:
        assert c.action in POOL
        assert c.slot_role == "uniform"


def _biased_slot_cfg():
    return replace(SELECTION, slots=(("no_op", 1), ("exploit", 2), ("smart_explore", 1), ("uniform", 1)))


def test_deterministic_with_seed():
    a = sample_candidates(POOL, [], rng=np.random.default_rng(123))
    b = sample_candidates(POOL, [], rng=np.random.default_rng(123))
    assert [c.action for c in a] == [c.action for c in b]
    assert [c.slot_role for c in a] == [c.slot_role for c in b]


def test_no_op_is_always_first_slot():
    rng = np.random.default_rng(7)
    cands = sample_candidates(POOL, [], rng=rng)
    assert cands[0].is_no_op
    assert cands[0].action is None
    assert sum(1 for c in cands if c.is_no_op) == 1


def test_exploit_slots_pull_recent_winners():
    rng = np.random.default_rng(0)
    rows = [
        _winner_row(0, None, False),                                    # no_op row
        _winner_row(0, "0.attention.softmax_to_relu2", True),
        _winner_row(1, None, False),
        _winner_row(1, "0.position.kerple_to_rope", True),
    ]
    cands = sample_candidates(POOL, rows, rng=rng, cfg=_biased_slot_cfg())
    exploit_actions = {c.action for c in cands if c.slot_role == "exploit"}
    assert "0.attention.softmax_to_relu2" in exploit_actions
    assert "0.position.kerple_to_rope" in exploit_actions


def test_exploit_dedupes_winners():
    rng = np.random.default_rng(0)
    same = "0.attention.softmax_to_relu2"
    rows = [
        _winner_row(i, None, False) for i in range(5)
    ] + [
        _winner_row(i, same, True) for i in range(5)
    ]
    cands = sample_candidates(POOL, rows, rng=rng, cfg=_biased_slot_cfg())
    exploit_actions = [c.action for c in cands if c.slot_role == "exploit"]
    # Only one exploit slot is the deduped winner; the second exploit must
    # fall back to a uniform fill (different action OR labelled fallback).
    assert exploit_actions.count(same) <= 1


def test_smart_explore_prefers_near_miss_family():
    rng = np.random.default_rng(0)
    rows = [
        # Tournament 0: no_op composite 0.0, near-miss relu2 had 0.3
        _winner_row(0, None, False, composite=0.0),
        _winner_row(0, "0.attention.softmax_to_relu2", False, composite=0.3),
        _winner_row(0, "0.attention.softmax_to_sigmoid", True, composite=0.5),
    ]
    cands = sample_candidates(POOL, rows, rng=rng, cfg=_biased_slot_cfg())
    explore = [c for c in cands if c.slot_role == "smart_explore"]
    assert explore, "should fill smart_explore slot"
    # The chosen explore action must be in the attention.softmax_to_relu2 family
    # (or another action in the same axis-target family).
    fam = explore[0].action.split(".")[1]   # axis
    assert fam == "attention"


def test_actions_drawn_from_pool_only():
    rng = np.random.default_rng(1)
    cands = sample_candidates(POOL, [], rng=rng)
    for c in cands[1:]:    # skip no_op
        assert c.action in POOL


def test_slate_size_equals_k():
    rng = np.random.default_rng(0)
    cands = sample_candidates(POOL, [], rng=rng)
    assert len(cands) == SELECTION.candidates_per_tournament


def test_empty_pool_still_emits_no_op_slot():
    rng = np.random.default_rng(0)
    cands = sample_candidates([], [], rng=rng)
    # With an empty pool we can't fill non-no_op slots, but the no_op slot
    # must still be present.
    assert cands and cands[0].is_no_op


def test_uniform_fallback_when_one_winner_in_history():
    rng = np.random.default_rng(0)
    rows = [
        _winner_row(0, None, False),
        _winner_row(0, "0.attention.softmax_to_relu2", True),
    ]
    cands = sample_candidates(POOL, rows, rng=rng, cfg=_biased_slot_cfg())
    # 1 exploit filled, 1 exploit_fallback_uniform should appear.
    fallback = [c for c in cands if c.slot_role == "exploit_fallback_uniform"]
    assert len(fallback) == 1


def test_blacklisted_actions_excluded_from_pool():
    """Faz 7: watchdog blacklist filters out rolled-back mutations."""
    rng = np.random.default_rng(0)
    blacklist = {"0.attention.softmax_to_relu2", "1.ffn.swiglu_to_geglu"}
    cands = sample_candidates(POOL, [], rng=rng, blacklist=blacklist)
    actions = [c.action for c in cands if c.action is not None]
    for blocked in blacklist:
        assert blocked not in actions


def test_blacklist_none_means_full_pool():
    """blacklist=None should behave identically to the old API."""
    rng = np.random.default_rng(0)
    cands_default = sample_candidates(POOL, [], rng=rng)
    rng2 = np.random.default_rng(0)
    cands_explicit = sample_candidates(POOL, [], rng=rng2, blacklist=None)
    assert [c.action for c in cands_default] == [c.action for c in cands_explicit]
