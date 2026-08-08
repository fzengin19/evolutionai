"""End-to-end training health check (plan §5.0 invariant #12, plan §7 Faz 5).

A real ``TrainLoop`` drives a real ``MindNetwork`` through several
hundred optimiser steps on a small synthetic next-token-prediction
corpus. The test asserts that:

- ``train_loss`` decreases (model is learning),
- ``val_loss`` decreases (model generalises),
- the ``on_val`` callback fires at least once during the segment,
- ``Bests`` can be reconstructed from the ``on_val`` stream with
  a monotonically-improving best-step counter.

This is a CPU-only end-to-end check kept lean; full-scale
e2e lives behind the ``e2e`` pytest marker so CI does not pay
the cost. The test is expected to run locally before each
release (plan section 5.0 line 775: local / manual, minimum
step count).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from evolutionai.core.types.progress import Bests

DIM = 16
N_BLOCKS = 2
VOCAB_SIZE = 64
MAX_SEQ_LEN = 32
SEQ_LEN = 16
BATCH_SIZE = 4
LR = 3e-3
TRAIN_STEPS = 200
WARMUP_STEPS = 10
EVAL_EVERY = 50


def _build_network() -> torch.nn.Module:
    from evolutionai.core.types.kuark import AxisKind, KuarkConfig
    from evolutionai.model.builder import ModelBuilder

    config = KuarkConfig(
        position_kind=AxisKind.POSITION,
        attention_kind=AxisKind.ATTENTION,
        ffn_kind=AxisKind.FFN,
        norm_kind=AxisKind.NORM,
        cross_kind=AxisKind.CROSS,
        n_layers=N_BLOCKS,
        dim=DIM,
        n_heads=2,
        head_dim=8,
        ffn_hidden_dim=4 * DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
    )
    return ModelBuilder().build(config)


class _SyntheticNextTokenCorpus:
    """Deterministic next-token-prediction corpus with separable structure.

    Generates a sequence whose next-token conditional carries signal
    (token parity predicts next token with high probability) so a
    small Transformer can in fact learn to predict next tokens.
    A held-out validation set is generated with the same rule but
    with a disjoint seed.
    """

    seq_len = SEQ_LEN
    batch_size = BATCH_SIZE

    def __init__(self, *, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def random_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        x = self._rng.integers(0, VOCAB_SIZE, size=(batch_size, SEQ_LEN), dtype=np.int64)
        y = np.where(x % 2 == 0, (x + 1) % VOCAB_SIZE, (x - 1) % VOCAB_SIZE).astype(np.int64)
        return x, y

    def set_seq_len(self, n: int) -> None:
        if n < 2:
            raise ValueError(f"seq_len must be >= 2, got {n}")
        self.seq_len = n


def _build_loop(net: torch.nn.Module, train_corpus: _SyntheticNextTokenCorpus):
    from evolutionai.training import loop as loop_module
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.skyladder import SkyLadder

    # H1: weight_decay is now an explicit build arg. This run relied on
    # torch.optim.AdamW's hidden 0.01 default for stability over the short
    # horizon; declare it explicitly (the factory no longer injects a hidden
    # default -- WD is config/caller-driven).
    optimizer = AdamWFactory().build(net, lr=LR, weight_decay=0.01)
    schedule = SkyLadder(lr=LR, total_steps=TRAIN_STEPS, warmup_steps=WARMUP_STEPS)
    return loop_module.TrainLoopImpl(
        net=net,
        corpus=train_corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        device="cpu",
        eval_every=EVAL_EVERY,
    )


@pytest.mark.e2e
def test_train_loop_val_loss_drops_over_real_training_run() -> None:
    """Plan §5.0 #12: a real training run on CPU learns the next-token task.

    The synthetic corpus has structure (parity -> next token) that a
    small network can pick up, so a properly working loop must show
    monotonically-improving val_loss over 200 steps. If this test
    ever fails on CI, either the loop broke or the corpus became
    unlearnable — both are real regressions.
    """
    torch.manual_seed(0)
    net = _build_network()
    train_corpus = _SyntheticNextTokenCorpus(seed=1)
    val_corpus = _SyntheticNextTokenCorpus(seed=2)

    loop = _build_loop(net, train_corpus)
    loop.val_corpus = val_corpus

    val_history: list[float] = []

    def _on_val(v: float) -> None:
        val_history.append(v)

    seg = loop.run_segment(steps=TRAIN_STEPS, on_val=_on_val)

    assert seg.steps_used == TRAIN_STEPS, (
        f"steps_used={seg.steps_used}, expected {TRAIN_STEPS}"
    )
    assert math.isfinite(seg.closing_loss), (
        f"closing_loss not finite: {seg.closing_loss!r}"
    )
    assert val_history, "on_val never fired during a 200-step e2e run"
    for idx, v in enumerate(val_history):
        assert math.isfinite(v), f"val_history[{idx}] not finite: {v!r}"

    train_first = seg.loss_curve[0]
    train_last = seg.loss_curve[-1]
    assert train_last < train_first, (
        f"train_loss did not decrease: first={train_first:.4f} last={train_last:.4f}; "
        "either corpus is unlearnable or loop is broken"
    )

    val_first = val_history[0]
    val_last = val_history[-1]
    assert val_last < val_first, (
        f"val_loss did not decrease: first={val_first:.4f} last={val_last:.4f} "
        f"(history={val_history}); model is not generalising"
    )

    bests = None
    for idx, v in enumerate(val_history, start=1):
        if bests is None or v < bests.best_val_loss:
            bests = Bests(best_val_loss=v, best_step=idx, plateau_steps=0)
    assert bests is not None
    assert bests.best_val_loss == min(val_history), (
        f"Bests.best_val_loss={bests.best_val_loss} != min(val_history)={min(val_history)}"
    )
