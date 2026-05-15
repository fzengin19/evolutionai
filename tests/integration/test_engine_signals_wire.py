"""Faz 13.A — engine wires LayerSignalCollector → signals_live.

The collector is opt-in: evolution-mode training starts it, takes a snapshot
on every val tick (before _eval_loss, so eval forwards don't pollute the
buffer), and the singleton becomes readable by the UI route.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mind.model.mind_model import MindModel
from mind.server import signals_live
from mind.training.engine import EngineConfig, train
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


def test_signals_live_populated_after_val_tick_in_evolution_mode(tmp_path: Path):
    signals_live.clear()
    assert signals_live.snapshot()["step"] is None

    model = _tiny_model()
    train_corpus = _InMemoryCorpus(seed=1)
    val_corpus = _InMemoryCorpus(seed=2)
    bucket_corpora = {
        "bucket_a": _InMemoryCorpus(seed=10),
        "bucket_b": _InMemoryCorpus(seed=11),
    }
    cfg = EngineConfig(
        total_steps=4, batch_size=4, seq_len=8, peak_lr=1e-3,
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

    snap = signals_live.snapshot()
    assert snap["step"] is not None and snap["step"] > 0
    # 2-layer model → 2 layer entries.
    assert len(snap["layers"]) == 2
    for layer in snap["layers"]:
        assert "layer_idx" in layer
        # grad_norm is finite after the first backward; entropy/saturation
        # may be NaN if the hook fired only during a no-grad pass — but in
        # train mode they should be populated.
        assert "grad_norm" in layer and "attn_entropy" in layer and "saturation" in layer


def test_signals_live_stays_idle_when_evolution_off(tmp_path: Path):
    signals_live.clear()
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
    snap = signals_live.snapshot()
    assert snap["step"] is None
    assert snap["layers"] == []
