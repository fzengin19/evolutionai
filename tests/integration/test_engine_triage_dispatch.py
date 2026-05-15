"""Faz 14 — engine dispatches to triage path when cfg.triage.enabled is True.

Closes the gap the unit + standalone integration suite leaves: those exercise
`run_triaged_tournament` directly but never verify that engine.train()'s lazy
dispatch (`if active_cfg.triage.enabled: ...`) actually picks the triage path
when SELECTION resolves to a triage-on preset. If the dispatch condition were
wrong (typo, stale flag), the user would silently get V0 single-stage and
nobody would notice — same TournamentOutcome shape comes back either way.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mind.config import SELECTION_FULL, TriageConfig
from mind.evolution.orchestrator import TournamentOutcome
from mind.evolution.sampling import Candidate
from mind.evolution.snapshot import capture
from mind.evolution.tournament import TournamentVerdict
from mind.model.mind_model import MindModel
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
    """Make `should_evaluate` fire exactly one plato signal in STEADY phase."""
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


def _patch_selection(monkeypatch, triage_enabled: bool):
    """Swap `mind.config.SELECTION` for a deep-copied V0 cfg with triage toggled.

    The engine reads `mind.config.SELECTION` dynamically (intentional, per the
    sacred `_cfgmod.SELECTION` resolution rule), so monkeypatch here lands.
    """
    from dataclasses import replace
    swapped = replace(
        SELECTION_FULL,
        triage=TriageConfig(enabled=triage_enabled, stage1_candidates=3,
                            stage1_probe_steps=2, top_k_survivors=2),
    )
    monkeypatch.setattr("mind.config.SELECTION", swapped)


def test_engine_calls_triage_when_enabled(tmp_path: Path, monkeypatch):
    """SELECTION.triage.enabled=True → engine uses run_triaged_tournament,
    NOT run_tournament."""
    _patch_selection(monkeypatch, triage_enabled=True)
    fired = _force_plato_once(monkeypatch)

    triage_calls = {"n": 0}
    tournament_calls = {"n": 0}

    def fake_triage(*args, **kwargs):
        triage_calls["n"] += 1
        # Engine passes model/optim via kwargs.
        model = kwargs["model"]
        optim = kwargs["optim"]
        return _make_canned_outcome(model, optim)

    def fake_run_tournament(*args, **kwargs):
        tournament_calls["n"] += 1
        raise AssertionError("run_tournament must not fire when triage is enabled")

    monkeypatch.setattr(
        "mind.evolution.triage.run_triaged_tournament", fake_triage,
    )
    monkeypatch.setattr(
        "mind.evolution.orchestrator.run_tournament", fake_run_tournament,
    )

    model = _tiny_model()
    train_corpus = _InMemoryCorpus(seed=1)
    val_corpus = _InMemoryCorpus(seed=2)
    bucket_corpora = {"bucket_a": _InMemoryCorpus(seed=10)}
    cfg = EngineConfig(
        total_steps=10, batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=1, decay_steps=1, weight_decay=0.0, grad_clip=1.0,
        val_every=2, val_batches=1, ckpt_every=0, log_every=1, seed=0,
    )
    train(
        model, train_corpus, val_corpus, cfg, tmp_path,
        bucket_corpora=bucket_corpora,
        sm_state=EngineSMState(),
        arena_log_path=tmp_path / "arena.jsonl",
        enable_evolution=True,
    )

    assert fired["once"] is True, "plato never fired — test bug"
    assert triage_calls["n"] == 1
    assert tournament_calls["n"] == 0


def test_engine_calls_single_stage_when_triage_disabled(tmp_path: Path, monkeypatch):
    """SELECTION.triage.enabled=False (V0) → engine uses run_tournament,
    NEVER touches run_triaged_tournament."""
    _patch_selection(monkeypatch, triage_enabled=False)
    fired = _force_plato_once(monkeypatch)

    triage_calls = {"n": 0}
    tournament_calls = {"n": 0}

    def fake_triage(*args, **kwargs):
        triage_calls["n"] += 1
        raise AssertionError("run_triaged_tournament must not fire when triage is disabled")

    def fake_run_tournament(*, model, optim, **kwargs):
        tournament_calls["n"] += 1
        return _make_canned_outcome(model, optim)

    monkeypatch.setattr(
        "mind.evolution.triage.run_triaged_tournament", fake_triage,
    )
    monkeypatch.setattr(
        "mind.evolution.orchestrator.run_tournament", fake_run_tournament,
    )

    model = _tiny_model()
    train_corpus = _InMemoryCorpus(seed=1)
    val_corpus = _InMemoryCorpus(seed=2)
    bucket_corpora = {"bucket_a": _InMemoryCorpus(seed=10)}
    cfg = EngineConfig(
        total_steps=10, batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=1, decay_steps=1, weight_decay=0.0, grad_clip=1.0,
        val_every=2, val_batches=1, ckpt_every=0, log_every=1, seed=0,
    )
    train(
        model, train_corpus, val_corpus, cfg, tmp_path,
        bucket_corpora=bucket_corpora,
        sm_state=EngineSMState(),
        arena_log_path=tmp_path / "arena.jsonl",
        enable_evolution=True,
    )

    assert fired["once"] is True
    assert triage_calls["n"] == 0
    assert tournament_calls["n"] == 1


def test_engine_passes_triage_log_path_when_arena_log_set(tmp_path: Path, monkeypatch):
    """Engine derives `triage_log_path` from `arena_log_path.parent` +
    cfg.triage.triage_log_filename when triage is on."""
    _patch_selection(monkeypatch, triage_enabled=True)
    _force_plato_once(monkeypatch)

    captured: dict[str, object] = {}

    def fake_triage(**kwargs):
        captured.update(kwargs)
        return _make_canned_outcome(kwargs["model"], kwargs["optim"])

    monkeypatch.setattr(
        "mind.evolution.triage.run_triaged_tournament", fake_triage,
    )

    model = _tiny_model()
    arena_dir = tmp_path / "logs"
    arena_dir.mkdir()
    arena_path = arena_dir / "arena.jsonl"
    cfg = EngineConfig(
        total_steps=10, batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=1, decay_steps=1, weight_decay=0.0, grad_clip=1.0,
        val_every=2, val_batches=1, ckpt_every=0, log_every=1, seed=0,
    )
    train(
        model, _InMemoryCorpus(seed=1), _InMemoryCorpus(seed=2), cfg, tmp_path,
        bucket_corpora={"bucket_a": _InMemoryCorpus(seed=10)},
        sm_state=EngineSMState(),
        arena_log_path=arena_path,
        enable_evolution=True,
    )

    triage_log_path = captured.get("triage_log_path")
    assert triage_log_path is not None
    assert Path(triage_log_path).parent == arena_dir
    assert Path(triage_log_path).name == "triage_log.jsonl"
