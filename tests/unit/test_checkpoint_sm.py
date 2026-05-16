"""Round-trip tests for state-machine checkpoint payloads."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mind.training.checkpoint import load_checkpoint, load_sm_state, save_checkpoint
from mind.training.engine import _load_skyladder_state_from_extra
from mind.training.skyladder import SkyLadderState
from mind.training.state_machine import EngineSMState


def _tiny_module():
    m = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    return m, opt


def test_save_load_round_trip_sm_state(tmp_path: Path):
    m, opt = _tiny_module()
    sm = EngineSMState(
        phase="BRANCHING",       # mid-tournament — should resume to STEADY
        tournament_index=4,
        last_tournament_step=12000,
        recent_winners=["0.attention.softmax_to_relu2", None],
        family_try_counts={"attention.relu2": 3, "ffn.geglu": 1},
        last_plato_reason="plato: slope -0.0008",
    )
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path, m, opt, None, step=12345,
        extra={"sm_state": sm.to_dict()},
    )

    payload = load_checkpoint(path, m, opt, map_location="cpu")
    state = load_sm_state(payload["extra"])
    # Phase forced to STEADY on resume
    assert state.phase == "STEADY"
    # Counters / history preserved
    assert state.tournament_index == 4
    assert state.last_tournament_step == 12000
    assert state.recent_winners == ["0.attention.softmax_to_relu2", None]
    assert state.family_try_counts == {"attention.relu2": 3, "ffn.geglu": 1}


def test_load_sm_state_handles_missing_field(tmp_path: Path):
    m, opt = _tiny_module()
    save_checkpoint(tmp_path / "ckpt.pt", m, opt, None, step=0, extra={})
    payload = load_checkpoint(tmp_path / "ckpt.pt", m, opt, map_location="cpu")
    state = load_sm_state(payload["extra"])
    # Defaults: fresh SM state
    assert state.phase == "STEADY"
    assert state.tournament_index == 0
    assert state.recent_winners == []


def test_load_skyladder_state_requires_serialized_state():
    saved = SkyLadderState(current_level=2, commits_at_level=4, last_ramp_step=300)
    state = _load_skyladder_state_from_extra({"skyladder_state": saved.to_dict()})
    assert state.current_level == 2
    assert state.commits_at_level == 4
    assert state.last_ramp_step == 300


def test_load_skyladder_state_rejects_missing_state():
    with pytest.raises(ValueError, match="skyladder_state"):
        _load_skyladder_state_from_extra({})
