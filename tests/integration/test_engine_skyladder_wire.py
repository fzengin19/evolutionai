"""Faz 13.A — engine wires SkyLadder ramp + commit counting.

  - Each COMMIT increments `commits_at_level` and republishes state.
  - When plato fires AND ramp prerequisites are met, the engine ramps to
    the next level instead of running a tournament that tick.
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import replace

import numpy as np
import torch

from mind.config import SELECTION_SMOKE, TriageConfig
from mind.evolution.orchestrator import TournamentOutcome
from mind.evolution.sampling import Candidate
from mind.evolution.snapshot import capture
from mind.evolution.tournament import TournamentVerdict
from mind.model.mind_model import MindModel
from mind.server import skyladder_live
from mind.training.engine import EngineConfig, train
from mind.training.optimizer import build_optimizer
from mind.training.state_machine import EngineSMState


class _InMemoryCorpus:
    def __init__(self, vocab_size: int = 64, seed: int = 0) -> None:
        self.vocab_size = vocab_size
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


def _single_stage_selection(monkeypatch) -> None:
    monkeypatch.setattr(
        "mind.config.SELECTION",
        replace(SELECTION_SMOKE, triage=TriageConfig(enabled=False)),
    )


def test_skyladder_live_advances_on_each_commit(tmp_path: Path, monkeypatch):
    """A no-op COMMIT path should bump commits_at_level on every tick that
    fires a tournament and produces a winner."""
    skyladder_live.clear()
    _single_stage_selection(monkeypatch)
    model = _tiny_model()
    train_corpus = _InMemoryCorpus(seed=1)
    val_corpus = _InMemoryCorpus(seed=2)
    bucket_corpora = {"bucket_a": _InMemoryCorpus(seed=10)}

    def fake_run_tournament(*, model, optim, **kwargs):
        snap = capture(model, optim)
        verdict = TournamentVerdict(
            winner_idx=0, winner_action=None, reason="forced",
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

    monkeypatch.setattr(
        "mind.evolution.orchestrator.run_tournament", fake_run_tournament,
    )

    from mind.signals.monitors import PlatoSignal
    fire_calls = {"n": 0}

    def fake_should_evaluate(state, *, current_step, history, scheduler_phase, **kw):
        # Fire plato ~3 times across the run — well below the L0→L1 unlock
        # threshold of 5, so the engine commits but never ramps.
        if state.phase != "STEADY":
            return PlatoSignal(False, "non-steady")
        fire_calls["n"] += 1
        if fire_calls["n"] in (2, 4, 6):
            return PlatoSignal(True, "test-forced")
        return PlatoSignal(False, "between-fires")

    monkeypatch.setattr("mind.training.engine.should_evaluate", fake_should_evaluate)

    cfg = EngineConfig(
        total_steps=10, batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=1, decay_steps=1, weight_decay=0.0, grad_clip=1.0,
        val_every=2, val_batches=1, ckpt_every=0, log_every=1, seed=0,
    )
    progress = train(
        model, train_corpus, val_corpus, cfg, tmp_path,
        bucket_corpora=bucket_corpora,
        sm_state=EngineSMState(),
        arena_log_path=tmp_path / "arena.jsonl",
        enable_evolution=True,
    )

    snap = skyladder_live.snapshot()
    assert snap["active"] is True
    # commits_at_level should reflect at least one commit (we forced plato
    # multiple times across 20 steps, val every 2 → 10 ticks, ~half fire).
    assert snap["commits_at_level"] >= 1
    # Without crossing the unlock threshold (5 commits at L0), we should
    # still be on level 0.
    assert snap["current_level"] == 0
    assert snap["max_seq_len"] == 256
    assert snap["last_ramp_event"] is None


def test_skyladder_ramps_when_threshold_reached(tmp_path: Path, monkeypatch):
    """Pre-seed the SkyLadderState to look like commits_at_level=5 and fire
    plato — the engine should ramp instead of running a tournament."""
    skyladder_live.clear()
    _single_stage_selection(monkeypatch)
    model = _tiny_model()
    train_corpus = _InMemoryCorpus(seed=1)
    val_corpus = _InMemoryCorpus(seed=2)
    bucket_corpora = {"bucket_a": _InMemoryCorpus(seed=10)}

    # Monkey-patch SkyLadderState.__init__ so the engine starts already at
    # L0 with 5 commits + last_ramp_step way back (so the min-gap is satisfied).
    from mind.training import skyladder as _sky

    original_init = _sky.SkyLadderState.__init__

    def biased_init(self):
        original_init(self)
        self.commits_at_level = 5
        self.last_ramp_step = -10**9

    monkeypatch.setattr(_sky.SkyLadderState, "__init__", biased_init)

    tournament_calls = {"n": 0}

    def fake_run_tournament(*args, **kwargs):
        tournament_calls["n"] += 1
        raise AssertionError("tournament should not fire when ramp is eligible")

    monkeypatch.setattr(
        "mind.evolution.orchestrator.run_tournament", fake_run_tournament,
    )

    from mind.signals.monitors import PlatoSignal
    fired = {"once": False}

    def fake_should_evaluate(state, *, current_step, history, scheduler_phase, **kw):
        if state.phase != "STEADY" or fired["once"]:
            return PlatoSignal(False, "already fired")
        if current_step >= 2:
            fired["once"] = True
            return PlatoSignal(True, "test-forced")
        return PlatoSignal(False, "warming")

    monkeypatch.setattr("mind.training.engine.should_evaluate", fake_should_evaluate)

    cfg = EngineConfig(
        total_steps=10, batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=1, decay_steps=1, weight_decay=0.0, grad_clip=1.0,
        val_every=2, val_batches=1, ckpt_every=0, log_every=1, seed=0,
    )
    progress = train(
        model, train_corpus, val_corpus, cfg, tmp_path,
        bucket_corpora=bucket_corpora,
        sm_state=EngineSMState(),
        arena_log_path=tmp_path / "arena.jsonl",
        enable_evolution=True,
    )

    assert tournament_calls["n"] == 0, "tournament should have been skipped"
    snap = skyladder_live.snapshot()
    assert snap["current_level"] == 1, f"expected ramp to L1, got {snap['current_level']}"
    assert snap["max_seq_len"] == 512
    assert snap["commits_at_level"] == 0  # apply_ramp resets the counter
    assert snap["last_ramp_event"] is not None
    assert snap["last_ramp_event"]["to_level"] == 1
    assert snap["last_ramp_event"]["to_max_seq_len"] == 512

    payload = torch.load(progress.ckpt_path, map_location="cpu", weights_only=False)
    saved_ladder = payload["extra"]["skyladder_state"]
    assert saved_ladder["current_level"] == 1
    assert saved_ladder["last_ramp_step"] >= 2


def test_skyladder_inactive_when_evolution_off(tmp_path: Path):
    skyladder_live.clear()
    model = _tiny_model()
    train_corpus = _InMemoryCorpus(seed=1)
    val_corpus = _InMemoryCorpus(seed=2)
    cfg = EngineConfig(
        total_steps=2, batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=1, decay_steps=1, weight_decay=0.0, grad_clip=1.0,
        val_every=2, val_batches=1, ckpt_every=0, log_every=1, seed=0,
    )
    train(
        model, train_corpus, val_corpus, cfg, tmp_path,
        enable_evolution=False,
    )
    snap = skyladder_live.snapshot()
    assert snap["active"] is False
    assert snap["current_level"] is None
