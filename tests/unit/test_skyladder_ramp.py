"""Faz 9 unit tests — SkyLadder sequence ramp."""
from __future__ import annotations

import pytest
import torch

from mind.config import MODEL
from mind.model.mind_model import MindModel
from mind.training.skyladder import (
    LEVELS,
    RampDecision,
    SkyLadderLevel,
    SkyLadderState,
    apply_ramp,
    reallocate_buffers,
    should_ramp_now,
)


# ---------------------------------------------------------------------------
# Level spec
# ---------------------------------------------------------------------------


def test_levels_have_expected_ramp_sequence():
    """Master plan §10: 256 → 512 → 1024 → 2048."""
    assert [L.max_seq_len for L in LEVELS] == [256, 512, 1024, 2048]


def test_levels_unlock_thresholds():
    """L0/L1/L2 unlock after 5 commits; L3 is terminal (0)."""
    assert LEVELS[0].commits_to_unlock_next == 5
    assert LEVELS[1].commits_to_unlock_next == 5
    assert LEVELS[2].commits_to_unlock_next == 5
    assert LEVELS[3].commits_to_unlock_next == 0


# ---------------------------------------------------------------------------
# SkyLadderState
# ---------------------------------------------------------------------------


def test_initial_state_is_l0_256():
    s = SkyLadderState()
    assert s.current_level == 0
    assert s.max_seq_len == 256
    assert s.commits_at_level == 0


def test_state_max_seq_len_tracks_current_level():
    s = SkyLadderState(current_level=2)
    assert s.max_seq_len == 1024


def test_state_to_from_dict_round_trip():
    s = SkyLadderState(current_level=1, commits_at_level=3, last_ramp_step=8000)
    d = s.to_dict()
    r = SkyLadderState.from_dict(d)
    assert r.current_level == 1
    assert r.commits_at_level == 3
    assert r.last_ramp_step == 8000


def test_state_from_empty_dict_uses_defaults():
    s = SkyLadderState.from_dict({})
    assert s.current_level == 0
    assert s.commits_at_level == 0


# ---------------------------------------------------------------------------
# should_ramp_now — terminal level
# ---------------------------------------------------------------------------


def test_no_ramp_at_terminal_l3():
    s = SkyLadderState(current_level=3, commits_at_level=100)
    d = should_ramp_now(s, plato_detected=True, tournament_active=False, current_step=200000)
    assert d.ramp is False
    assert "terminal" in d.reason.lower()


# ---------------------------------------------------------------------------
# should_ramp_now — freeze + plato + commit count
# ---------------------------------------------------------------------------


def test_no_ramp_during_active_tournament():
    """Master plan §10 hard rule: never ramp during freeze."""
    s = SkyLadderState(current_level=0, commits_at_level=10)
    d = should_ramp_now(s, plato_detected=True, tournament_active=True, current_step=10000)
    assert d.ramp is False
    assert "tournament" in d.reason.lower()


def test_no_ramp_without_plato():
    s = SkyLadderState(current_level=0, commits_at_level=10)
    d = should_ramp_now(s, plato_detected=False, tournament_active=False, current_step=10000)
    assert d.ramp is False
    assert "plato" in d.reason.lower()


def test_no_ramp_before_commit_threshold():
    """L0 → L1 needs 5 commits; with only 3 we should not ramp."""
    s = SkyLadderState(current_level=0, commits_at_level=3)
    d = should_ramp_now(s, plato_detected=True, tournament_active=False, current_step=10000)
    assert d.ramp is False
    assert "commits" in d.reason.lower()


def test_ramp_l0_to_l1_when_all_conditions_met():
    s = SkyLadderState(current_level=0, commits_at_level=5)
    d = should_ramp_now(s, plato_detected=True, tournament_active=False, current_step=10000)
    assert d.ramp is True
    assert d.to_level == 1
    assert d.to_max_seq_len == 512


def test_ramp_l1_to_l2():
    s = SkyLadderState(current_level=1, commits_at_level=5)
    d = should_ramp_now(s, plato_detected=True, tournament_active=False, current_step=20000)
    assert d.ramp is True
    assert d.to_level == 2
    assert d.to_max_seq_len == 1024


# ---------------------------------------------------------------------------
# L2 → L3 needs long-context bottleneck
# ---------------------------------------------------------------------------


def test_l2_to_l3_blocked_without_long_context_signal():
    """Plan: L2 → L3 also requires `long_context_bottleneck` signal."""
    s = SkyLadderState(current_level=2, commits_at_level=10)
    d = should_ramp_now(s, plato_detected=True, tournament_active=False,
                        current_step=50000, long_context_bottleneck=False)
    assert d.ramp is False
    assert "long-context" in d.reason.lower()


def test_l2_to_l3_fires_with_long_context_signal():
    s = SkyLadderState(current_level=2, commits_at_level=5)
    d = should_ramp_now(s, plato_detected=True, tournament_active=False,
                        current_step=50000, long_context_bottleneck=True)
    assert d.ramp is True
    assert d.to_level == 3
    assert d.to_max_seq_len == 2048


# ---------------------------------------------------------------------------
# Min step gap between ramps
# ---------------------------------------------------------------------------


def test_min_steps_between_ramps_enforced():
    """Two ramps within 1000 steps shouldn't happen even with all signals on."""
    s = SkyLadderState(current_level=1, commits_at_level=5, last_ramp_step=10000)
    d = should_ramp_now(s, plato_detected=True, tournament_active=False,
                        current_step=10500, min_steps_between_ramps=2000)
    assert d.ramp is False
    assert "min-gap" in d.reason.lower()


def test_min_steps_gap_satisfied_allows_ramp():
    s = SkyLadderState(current_level=1, commits_at_level=5, last_ramp_step=10000)
    d = should_ramp_now(s, plato_detected=True, tournament_active=False,
                        current_step=13000, min_steps_between_ramps=2000)
    assert d.ramp is True


# ---------------------------------------------------------------------------
# Buffer reallocation — kerple
# ---------------------------------------------------------------------------


def _make_v0_kerple_model() -> MindModel:
    """V0 kerple model, max_seq_len=256."""
    torch.manual_seed(0)
    return MindModel(
        vocab_size=64, dim=16, n_layers=2, n_heads=2, head_dim=8, ffn_mult=2,
        max_seq_len=256, tied_embeddings=True,
        position_kind="kerple",
    )


def test_reallocate_kerple_extends_dist_buffer():
    model = _make_v0_kerple_model()
    before = model.blocks[0].pos.dist.shape
    assert before == (256, 256)
    reallocate_buffers(model, new_max_seq_len=512)
    after = model.blocks[0].pos.dist.shape
    assert after == (512, 512)
    assert model.blocks[0].pos.max_seq_len == 512


def test_reallocate_kerple_forward_works_at_new_length():
    """After reallocation, forward at the new seq len must succeed."""
    model = _make_v0_kerple_model()
    reallocate_buffers(model, new_max_seq_len=512)
    x = torch.randint(0, 64, (2, 500))
    out = model(x)
    assert out.shape == (2, 500, 64)


def test_reallocate_is_noop_when_new_length_smaller_or_equal():
    """Shrinking is not supported (and rarely useful); calling with smaller
    or equal length is a no-op."""
    model = _make_v0_kerple_model()
    before = model.blocks[0].pos.dist.shape
    reallocate_buffers(model, new_max_seq_len=128)
    after = model.blocks[0].pos.dist.shape
    assert before == after


# ---------------------------------------------------------------------------
# Buffer reallocation — rope
# ---------------------------------------------------------------------------


def _make_rope_model() -> MindModel:
    torch.manual_seed(0)
    return MindModel(
        vocab_size=64, dim=16, n_layers=2, n_heads=2, head_dim=8, ffn_mult=2,
        max_seq_len=256, tied_embeddings=True,
        position_kind="rope",
    )


def test_reallocate_rope_extends_cos_sin_tables():
    model = _make_rope_model()
    assert model.blocks[0].pos.cos_cache.shape[-2] == 256
    reallocate_buffers(model, new_max_seq_len=1024)
    assert model.blocks[0].pos.cos_cache.shape[-2] == 1024
    assert model.blocks[0].pos.sin_cache.shape[-2] == 1024
    assert model.blocks[0].pos.max_seq_len == 1024


def test_reallocate_rope_forward_at_new_length():
    model = _make_rope_model()
    reallocate_buffers(model, new_max_seq_len=512)
    x = torch.randint(0, 64, (2, 500))
    out = model(x)
    assert out.shape == (2, 500, 64)


# ---------------------------------------------------------------------------
# apply_ramp — orchestrate state + buffer update
# ---------------------------------------------------------------------------


def test_apply_ramp_advances_state_and_resets_commits():
    model = _make_v0_kerple_model()
    state = SkyLadderState(current_level=0, commits_at_level=5)
    decision = RampDecision(ramp=True, reason="L0→L1", to_level=1, to_max_seq_len=512)
    apply_ramp(state, model, current_step=10000, decision=decision)
    assert state.current_level == 1
    assert state.commits_at_level == 0     # reset
    assert state.last_ramp_step == 10000
    assert model.blocks[0].pos.max_seq_len == 512


def test_apply_ramp_rejects_non_ramp_decision():
    model = _make_v0_kerple_model()
    state = SkyLadderState()
    no_ramp = RampDecision(ramp=False, reason="nope")
    with pytest.raises(ValueError):
        apply_ramp(state, model, current_step=100, decision=no_ramp)


# ---------------------------------------------------------------------------
# End-to-end: 4-step ladder
# ---------------------------------------------------------------------------


def test_end_to_end_ladder_progression():
    """Full L0 → L3 climb."""
    model = _make_v0_kerple_model()
    state = SkyLadderState()
    # L0 → L1
    state.commits_at_level = 5
    d = should_ramp_now(state, plato_detected=True, tournament_active=False, current_step=10000)
    assert d.ramp and d.to_level == 1
    apply_ramp(state, model, current_step=10000, decision=d)
    assert state.current_level == 1
    # L1 → L2
    state.commits_at_level = 5
    d = should_ramp_now(state, plato_detected=True, tournament_active=False, current_step=25000)
    assert d.ramp and d.to_level == 2
    apply_ramp(state, model, current_step=25000, decision=d)
    # L2 → L3 needs long_context signal
    state.commits_at_level = 5
    d = should_ramp_now(state, plato_detected=True, tournament_active=False,
                        current_step=50000, long_context_bottleneck=True)
    assert d.ramp and d.to_level == 3
    apply_ramp(state, model, current_step=50000, decision=d)
    assert model.blocks[0].pos.max_seq_len == 2048
    # L3 is terminal
    state.commits_at_level = 100
    d = should_ramp_now(state, plato_detected=True, tournament_active=False,
                        current_step=100000, long_context_bottleneck=True)
    assert d.ramp is False
