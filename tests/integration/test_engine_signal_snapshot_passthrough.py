"""Faz A1: engine passes a live SignalSnapshot into tournament dispatch.

Plan §4.4 + Remediation §3.A1: the master plan compliance commit left
`signal_snapshot=None` flowing through engine → triage/orchestrator → dispatcher,
killing the entire candidate-bias pipeline (topology target ranking, MultiSkip
depth selection). This test pins the wiring so a regression that re-introduces
the None default fails loudly.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from mind.config import SELECTION_FULL, TriageConfig
from mind.evolution.orchestrator import TournamentOutcome
from mind.evolution.sampling import Candidate
from mind.evolution.snapshot import capture
from mind.evolution.tournament import TournamentVerdict
from mind.model.mind_model import MindModel
from mind.signals.candidates import SignalSnapshot
from mind.training.engine import EngineConfig, train
from mind.training.optimizer import build_optimizer
from mind.training.state_machine import EngineSMState


class _InMemoryCorpus:
    def __init__(self, seed: int = 0, vocab_size: int = 64) -> None:
        self.tokens = np.random.default_rng(seed).integers(
            0, vocab_size, size=(2048,), dtype=np.int64
        )

    def random_batch(self, batch_size: int, rng=None):
        rng = rng or np.random.default_rng()
        seq_len = 8
        starts = rng.integers(0, len(self.tokens) - seq_len - 1, size=batch_size)
        idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
        chunk = self.tokens[idx]
        return chunk[:, :-1], chunk[:, 1:]


def _tiny_model() -> MindModel:
    torch.manual_seed(0)
    return MindModel(
        vocab_size=64, dim=8, n_layers=2, n_heads=2, head_dim=4, ffn_mult=3,
        max_seq_len=16, tied_embeddings=True, position_kind="kerple",
    )


def _make_canned_outcome(model, optim) -> TournamentOutcome:
    snap = capture(model, optim)
    verdict = TournamentVerdict(
        winner_idx=0, winner_action=None, reason="forced-test",
        composite=[1.0], per_metric_z=[{}], pareto_wins=[6],
        diversity=[], bootstrap_ci=[None], ci_overlaps_no_op=[False],
        veto_reasons=[None],
    )
    return TournamentOutcome(
        verdict=verdict,
        candidates=[Candidate("no_op", None)],
        records=[{"action": None}],
        tournament_id=0, wall_clock_sec=0.0,
        new_optim=build_optimizer(model, lr=1e-3, weight_decay=0.0),
        pre_commit_snapshot=snap,
    )


def _force_plato_once(monkeypatch) -> dict[str, bool]:
    from mind.signals.monitors import PlatoSignal
    fired = {"once": False}

    def fake_should_evaluate(state, *, current_step, history, scheduler_phase, **kw):
        if state.phase != "STEADY" or fired["once"]:
            return PlatoSignal(False, "skip")
        if current_step >= 2:
            fired["once"] = True
            return PlatoSignal(True, "test-forced")
        return PlatoSignal(False, "warming")

    monkeypatch.setattr("mind.training.engine.should_evaluate", fake_should_evaluate)
    return fired


def _patch_selection(monkeypatch, *, triage_enabled: bool, topology_bias_n: int = 4):
    swapped = replace(
        SELECTION_FULL,
        triage=TriageConfig(
            enabled=triage_enabled,
            stage1_candidates=3,
            stage1_probe_steps=2,
            top_k_survivors=2,
            topology_signal_bias_n=topology_bias_n,
        ),
    )
    monkeypatch.setattr("mind.config.SELECTION", swapped)


def test_engine_passes_signal_snapshot_to_triage(tmp_path: Path, monkeypatch):
    """When triage is on and topology_signal_bias_n > 0, the engine must
    pass a SignalSnapshot (not None) into run_triaged_tournament."""
    _patch_selection(monkeypatch, triage_enabled=True, topology_bias_n=4)
    fired = _force_plato_once(monkeypatch)

    captured: dict[str, object] = {}

    def fake_triage(**kwargs):
        captured.update(kwargs)
        return _make_canned_outcome(kwargs["model"], kwargs["optim"])

    monkeypatch.setattr("mind.evolution.triage.run_triaged_tournament", fake_triage)

    model = _tiny_model()
    cfg = EngineConfig(
        total_steps=10, batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=1, decay_steps=1, weight_decay=0.0, grad_clip=1.0,
        val_every=2, val_batches=1, ckpt_every=0, log_every=1, seed=0,
    )
    train(
        model,
        _InMemoryCorpus(seed=1),
        _InMemoryCorpus(seed=2),
        cfg,
        tmp_path,
        bucket_corpora={"bucket_a": _InMemoryCorpus(seed=10)},
        sm_state=EngineSMState(),
        arena_log_path=tmp_path / "arena.jsonl",
        enable_evolution=True,
    )

    assert fired["once"] is True
    assert "signal_snapshot" in captured, (
        "engine must include signal_snapshot in kwargs (Remediation §3.A1)"
    )
    snap = captured["signal_snapshot"]
    assert snap is not None, (
        "engine must NOT pass signal_snapshot=None when topology_signal_bias_n > 0 "
        "(the bug Faz A1 closes)"
    )
    assert isinstance(snap, SignalSnapshot)
    assert snap.step >= 2
    # per_layer_grad_norm contains live grads from the last backward.
    # (entropy/saturation may be empty on a 2-step warmup window — that's fine,
    # the dict-of-floats shape is what matters here.)
    assert isinstance(snap.per_layer_entropy, dict)
    assert isinstance(snap.per_layer_grad_norm, dict)
    assert isinstance(snap.per_layer_saturation, dict)


def test_engine_skips_snapshot_when_topology_bias_disabled(tmp_path: Path, monkeypatch):
    """topology_signal_bias_n=0 → signal_snapshot stays None (cheap path)."""
    _patch_selection(monkeypatch, triage_enabled=True, topology_bias_n=0)
    _force_plato_once(monkeypatch)

    captured: dict[str, object] = {}

    def fake_triage(**kwargs):
        captured.update(kwargs)
        return _make_canned_outcome(kwargs["model"], kwargs["optim"])

    monkeypatch.setattr("mind.evolution.triage.run_triaged_tournament", fake_triage)

    model = _tiny_model()
    cfg = EngineConfig(
        total_steps=10, batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=1, decay_steps=1, weight_decay=0.0, grad_clip=1.0,
        val_every=2, val_batches=1, ckpt_every=0, log_every=1, seed=0,
    )
    train(
        model,
        _InMemoryCorpus(seed=1),
        _InMemoryCorpus(seed=2),
        cfg,
        tmp_path,
        bucket_corpora={"bucket_a": _InMemoryCorpus(seed=10)},
        sm_state=EngineSMState(),
        arena_log_path=tmp_path / "arena.jsonl",
        enable_evolution=True,
    )

    assert captured.get("signal_snapshot") is None, (
        "with topology_signal_bias_n=0 the engine should skip capture (perf)"
    )
