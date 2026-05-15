"""End-to-end test: training loop with evolution hooks (Faz 6).

Forces a plato signal early so we can verify the engine pauses, runs a
tournament via the orchestrator, and resumes — all in one pytest process on
CPU with a tiny model. ~5-8 seconds wall-clock.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mind.config import SELECTION_SMOKE, SignalsConfig
from mind.evolution.arena_log import ArenaLog
from mind.model.mind_model import MindModel
from mind.training.engine import EngineConfig, train
from mind.training.state_machine import EngineSMState


class _InMemoryCorpus:
    def __init__(self, vocab_size: int = 64, seed: int = 0) -> None:
        self.vocab_size = vocab_size
        self.tokens = np.random.default_rng(seed).integers(0, vocab_size, size=(4096,), dtype=np.int64)

    def random_batch(self, batch_size: int, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        seq_len = 16
        starts = rng.integers(0, len(self.tokens) - seq_len - 1, size=batch_size)
        idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
        chunk = self.tokens[idx]
        return chunk[:, :-1], chunk[:, 1:]


def _tiny_model():
    return MindModel(
        vocab_size=64, dim=16, n_layers=2, n_heads=2, head_dim=8, ffn_mult=2,
        max_seq_len=32, tied_embeddings=True,
    )


def _force_fire_plato_history(progress_step: int) -> list[dict]:
    """Return a fake history that detect_plato will accept as 'platoed'."""
    return [
        {"step": progress_step - 900 + i * 100,
         "loss": 5.0, "val_loss": 5.0, "lr": 1e-4}
        for i in range(10)
    ]


def test_evolution_disabled_runs_as_before(tmp_path: Path):
    """When `enable_evolution=False` the loop behaves exactly like Faz 3."""
    torch.manual_seed(0)
    model = _tiny_model()
    train_corpus = _InMemoryCorpus(seed=1)
    val_corpus = _InMemoryCorpus(seed=2)
    cfg = EngineConfig(
        total_steps=10, batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=2, decay_steps=2,
        weight_decay=0.0, grad_clip=1.0, val_every=5, val_batches=1,
        ckpt_every=0, log_every=2, seed=0,
    )

    progress = train(
        model, train_corpus, val_corpus, cfg, tmp_path,
        enable_evolution=False,
    )
    assert progress.phase in ("done", "training")
    # No arena log written
    assert not (tmp_path / "arena_log.jsonl").exists()


def test_evolution_requires_bucket_corpora(tmp_path: Path):
    cfg = EngineConfig(total_steps=4, batch_size=4, seq_len=8, peak_lr=1e-3,
                       warmup_steps=1, decay_steps=1, val_every=2, val_batches=1,
                       ckpt_every=0, log_every=2, seed=0)
    with pytest.raises(ValueError, match="bucket_corpora"):
        train(_tiny_model(), _InMemoryCorpus(), _InMemoryCorpus(),
              cfg, tmp_path, enable_evolution=True)


def test_evolution_fires_tournament_on_plato(tmp_path: Path):
    """Pre-seed history that satisfies the plato detector, then run engine."""
    torch.manual_seed(0)
    model = _tiny_model()
    train_corpus = _InMemoryCorpus(seed=1)
    val_corpus = _InMemoryCorpus(seed=2)

    # Lax SignalsConfig so plato fires immediately during this short run.
    from mind import config as mc
    original = mc.SIGNALS
    mc.SIGNALS = SignalsConfig(
        plato_window_steps=1000,
        plato_slope_threshold_nat_per_100_steps=10.0,    # accept anything
        plato_min_steps_before_fire=5,                    # almost no wait
        plato_ema_alpha=0.5,
        plato_require_phase="stable",
        rearm_after_tournament_steps=0,
    )
    # Patch the imported alias in monitors too (it was bound at import-time).
    import mind.signals.monitors as mon
    mon.SIGNALS = mc.SIGNALS

    cfg = EngineConfig(
        total_steps=40,                # enough for warmup → stable
        batch_size=4, seq_len=8, peak_lr=1e-3,
        warmup_steps=2, decay_steps=4,    # stable phase exists ~step 2..36
        weight_decay=0.0, grad_clip=1.0,
        val_every=2, val_batches=1,
        ckpt_every=0, log_every=2, seed=0,
    )

    bucket_corpora = {
        "bucket_a": _InMemoryCorpus(seed=10),
        "bucket_b": _InMemoryCorpus(seed=11),
    }
    sm_state = EngineSMState()
    arena = tmp_path / "arena_log.jsonl"

    # Smoke probe — small steps to keep test fast.
    from mind.config import SELECTION_SMOKE as smoke
    from dataclasses import replace
    import mind.config as cfgmod
    cfgmod.SELECTION = replace(smoke, probe_steps=4, probe_eval_count=2,
                                eval_tail_window=2, candidates_per_tournament=3,
                                slots=(("no_op", 1), ("uniform", 2)),
                                sig_margin_floor=0.0, pareto_min_wins=0,
                                triage=replace(
                                    smoke.triage,
                                    stage1_candidates=3,
                                    stage1_probe_steps=2,
                                    top_k_survivors=2,
                                    near_miss_family_bias_n=0,
                                    reroll_budget=0,
                                ))

    try:
        progress = train(
            model, train_corpus, val_corpus, cfg, tmp_path,
            bucket_corpora=bucket_corpora,
            sm_state=sm_state,
            arena_log_path=arena,
            enable_evolution=True,
        )
    finally:
        # Restore globals so other tests don't see the patched SIGNALS.
        mc.SIGNALS = original
        mon.SIGNALS = original

    # SM is back to STEADY after the tournament(s)
    assert sm_state.phase == "STEADY"
    # At least one tournament fired
    assert sm_state.tournament_index >= 1, (
        f"no tournament fired during {progress.step}-step run; "
        f"last plato reason: {sm_state.last_plato_reason}"
    )
    # arena_log got at least one tournament's worth of records (3 candidates)
    rows = ArenaLog(arena).read_all()
    assert len(rows) >= 3
    # First candidate of every tournament is no_op
    by_tid: dict[int, list[dict]] = {}
    for r in rows:
        by_tid.setdefault(r["tournament_id"], []).append(r)
    for tid, cands in by_tid.items():
        cands.sort(key=lambda r: r["candidate_idx"])
        assert cands[0]["action"] is None, f"tournament {tid}: slot 0 should be no_op"
