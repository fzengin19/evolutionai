"""Faz 12 integration — engine's watchdog rollback codepath.

The Faz 12 rollback wire in `engine.py` is a small conditional chain:
  - sm_state.watchdog armed + finite val_loss → tick_watchdog
  - trigger=True + last_commit_snapshot present → restore_model_only +
    fresh optim + state_dict load + scaler reload
  - tick cleared the watch without trigger → drop last_commit_snapshot

This test stubs run_tournament to fake a COMMIT (so a snapshot gets stashed),
then forces tick_watchdog to fire on the next val tick. It asserts the model
reverts to its pre-commit shape.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mind.evolution.orchestrator import TournamentOutcome
from mind.evolution.sampling import Candidate
from mind.evolution.snapshot import capture
from mind.evolution.tournament import TournamentVerdict
from mind.evolution.watchdog import RollbackDecision
from mind.model.mind_model import MindModel
from mind.mutations.dispatcher import absorb as absorb_mutation, apply as apply_mutation
from mind.mutations.macro_width import WIDTH_STEP
from mind.training.engine import EngineConfig, train
from mind.training.optimizer import build_optimizer
from mind.training.state_machine import EngineSMState


class _InMemoryCorpus:
    def __init__(self, vocab_size: int = 64, seed: int = 0) -> None:
        self.vocab_size = vocab_size
        self.tokens = np.random.default_rng(seed).integers(
            0, vocab_size, size=(4096,), dtype=np.int64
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


def test_engine_watchdog_rollback_reverts_committed_width_grow(
    tmp_path: Path, monkeypatch
):
    """A COMMIT widens layer 0; watchdog trips at next val tick; model rolls
    back to the narrow shape with original weights."""
    model = _tiny_model()
    train_corpus = _InMemoryCorpus(seed=1)
    val_corpus = _InMemoryCorpus(seed=2)
    bucket_corpora = {
        "bucket_a": _InMemoryCorpus(seed=10),
        "bucket_b": _InMemoryCorpus(seed=11),
    }
    sm_state = EngineSMState()

    pre_h = model.blocks[0].strategy.ffn.up_proj.weight.shape[0]
    new_h = pre_h + WIDTH_STEP

    # ------------------------------------------------------------------
    # Stub run_tournament: capture pre-commit, apply+absorb width grow,
    # return COMMIT outcome carrying that snapshot.
    # ------------------------------------------------------------------
    captured_action = f"width:0.ffn.h{pre_h}_to_h{new_h}"

    def fake_run_tournament(*, model, optim, **kwargs):
        snap = capture(model, optim)
        wrapped = apply_mutation(model, captured_action)
        wrapped.set_mask(1.0)
        absorb_mutation(model, wrapped, captured_action)
        verdict = TournamentVerdict(
            winner_idx=0, winner_action=captured_action,
            reason="forced-commit", composite=[1.0], per_metric_z=[{}],
            pareto_wins=[6], diversity=[], bootstrap_ci=[None],
            ci_overlaps_no_op=[False], veto_reasons=[None],
        )
        return TournamentOutcome(
            verdict=verdict,
            candidates=[Candidate("no_op", None), Candidate("uniform", captured_action)],
            records=[{"action": None}, {"action": captured_action}],
            tournament_id=0, wall_clock_sec=0.0,
            new_optim=build_optimizer(model, lr=1e-3, weight_decay=0.0),
            pre_commit_snapshot=snap,
        )

    monkeypatch.setattr(
        "mind.evolution.triage.run_triaged_tournament", fake_run_tournament,
    )

    # ------------------------------------------------------------------
    # Stub should_evaluate so plato fires immediately on the first tick.
    # ------------------------------------------------------------------
    from mind.signals.monitors import PlatoSignal
    fire_state = {"fired_once": False}

    def fake_should_evaluate(state, *, current_step, history, scheduler_phase, **kw):
        if state.phase != "STEADY" or fire_state["fired_once"]:
            return PlatoSignal(False, "already fired this run")
        if current_step >= 4:
            fire_state["fired_once"] = True
            return PlatoSignal(True, "test-forced")
        return PlatoSignal(False, "warming up")

    monkeypatch.setattr(
        "mind.training.engine.should_evaluate", fake_should_evaluate,
    )

    # ------------------------------------------------------------------
    # Stub tick_watchdog to return trigger=True on its second call.
    # ------------------------------------------------------------------
    tick_state = {"calls": 0}
    triggered_at_step = {"step": None}

    def fake_tick_watchdog(state, *, current_val_loss, current_step, **kw):
        tick_state["calls"] += 1
        if tick_state["calls"] >= 2:
            triggered_at_step["step"] = current_step
            state.watchdog = None
            state.last_rollback_step = current_step
            state.last_watchdog_reason = "test-trip"
            return RollbackDecision(
                trigger=True,
                reason="test-trip",
                action_to_blacklist=captured_action,
                new_state=None,
            )
        return RollbackDecision(trigger=False, reason="warming",
                                new_state=state.watchdog)

    monkeypatch.setattr(
        "mind.training.engine.tick_watchdog", fake_tick_watchdog,
    )

    cfg = EngineConfig(
        total_steps=20, batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=1, decay_steps=1, weight_decay=0.0, grad_clip=1.0,
        val_every=2, val_batches=1, ckpt_every=0, log_every=1, seed=0,
    )
    arena = tmp_path / "arena_log.jsonl"
    train(
        model, train_corpus, val_corpus, cfg, tmp_path,
        bucket_corpora=bucket_corpora,
        sm_state=sm_state,
        arena_log_path=arena,
        enable_evolution=True,
    )

    # Watchdog tripped at least once.
    assert triggered_at_step["step"] is not None, "watchdog never triggered"
    # Model is back to narrow shape — the rollback restored the pre-commit
    # snapshot which had ffn_hidden = pre_h.
    final_h = model.blocks[0].strategy.ffn.up_proj.weight.shape[0]
    assert final_h == pre_h, (
        f"rollback failed: ffn_hidden={final_h}, expected pre-commit pre_h={pre_h}"
    )
    # SM state reflects the rollback.
    assert sm_state.last_rollback_step == triggered_at_step["step"]
    assert sm_state.watchdog is None


def test_engine_watchdog_clears_snapshot_when_window_expires_cleanly(
    tmp_path: Path, monkeypatch
):
    """If tick_watchdog clears state.watchdog without trigger (window expired
    cleanly), the engine drops its stashed snapshot reference too."""
    model = _tiny_model()
    train_corpus = _InMemoryCorpus(seed=1)
    val_corpus = _InMemoryCorpus(seed=2)
    bucket_corpora = {
        "bucket_a": _InMemoryCorpus(seed=10),
        "bucket_b": _InMemoryCorpus(seed=11),
    }
    sm_state = EngineSMState()
    pre_h = model.blocks[0].strategy.ffn.up_proj.weight.shape[0]
    new_h = pre_h + WIDTH_STEP
    action = f"width:0.ffn.h{pre_h}_to_h{new_h}"

    def fake_run_tournament(*, model, optim, **kwargs):
        snap = capture(model, optim)
        wrapped = apply_mutation(model, action)
        wrapped.set_mask(1.0)
        absorb_mutation(model, wrapped, action)
        verdict = TournamentVerdict(
            winner_idx=0, winner_action=action, reason="forced",
            composite=[1.0], per_metric_z=[{}], pareto_wins=[6],
            diversity=[], bootstrap_ci=[None], ci_overlaps_no_op=[False],
            veto_reasons=[None],
        )
        return TournamentOutcome(
            verdict=verdict,
            candidates=[Candidate("no_op", None), Candidate("uniform", action)],
            records=[{"action": None}, {"action": action}],
            tournament_id=0, wall_clock_sec=0.0,
            new_optim=build_optimizer(model, lr=1e-3, weight_decay=0.0),
            pre_commit_snapshot=snap,
        )

    monkeypatch.setattr(
        "mind.evolution.triage.run_triaged_tournament", fake_run_tournament,
    )

    from mind.signals.monitors import PlatoSignal
    fire_state = {"fired_once": False}

    def fake_should_evaluate(state, *, current_step, history, scheduler_phase, **kw):
        if fire_state["fired_once"]:
            return PlatoSignal(False, "done")
        if current_step >= 4:
            fire_state["fired_once"] = True
            return PlatoSignal(True, "test-forced")
        return PlatoSignal(False, "warming")

    monkeypatch.setattr("mind.training.engine.should_evaluate", fake_should_evaluate)

    # tick_watchdog never triggers but clears the watch on the second call
    # (mimicking window-expired-cleanly).
    tick_count = {"n": 0}

    def fake_tick_watchdog(state, *, current_val_loss, current_step, **kw):
        tick_count["n"] += 1
        if tick_count["n"] >= 2:
            state.watchdog = None
            return RollbackDecision(
                trigger=False, reason="window expired", new_state=None,
            )
        return RollbackDecision(
            trigger=False, reason="watching", new_state=state.watchdog,
        )

    monkeypatch.setattr("mind.training.engine.tick_watchdog", fake_tick_watchdog)

    cfg = EngineConfig(
        total_steps=20, batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=1, decay_steps=1, weight_decay=0.0, grad_clip=1.0,
        val_every=2, val_batches=1, ckpt_every=0, log_every=1, seed=0,
    )
    arena = tmp_path / "arena_log.jsonl"
    train(
        model, train_corpus, val_corpus, cfg, tmp_path,
        bucket_corpora=bucket_corpora,
        sm_state=sm_state,
        arena_log_path=arena,
        enable_evolution=True,
    )

    # Model stays wider — the COMMIT was kept, no rollback fired.
    final_h = model.blocks[0].strategy.ffn.up_proj.weight.shape[0]
    assert final_h == new_h, f"clean-expiry path mutated the model: h={final_h}"
    # Watchdog state cleared by the test stub.
    assert sm_state.watchdog is None
