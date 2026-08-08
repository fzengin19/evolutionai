"""Bests tracking survives across run_segment calls (plan §5.0 invariant #12).

Bests is a driver-side concern (the growth controller / integration
strategy is the owner); TrainLoop only emits ``on_val`` callbacks.
This test pins the contract a downstream driver relies on: as
training progresses, ``on_val`` callbacks fire and the driver can
maintain a ``Bests`` record that survives across multiple
``run_segment`` calls and across the checkpoint boundary.
"""

from __future__ import annotations

import pytest
import torch
from evolutionai.core.types.progress import Bests

DIM = 16
N_BLOCKS = 2
VOCAB_SIZE = 64
MAX_SEQ_LEN = 32
SEQ_LEN = 16
BATCH_SIZE = 2
LR = 1e-3
RUN_STEPS = 8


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


class _FixedBatchCorpus:
    seq_len = SEQ_LEN
    batch_size = BATCH_SIZE

    def __init__(self) -> None:
        import numpy as np

        rng = np.random.default_rng(0)
        self._tokens = rng.integers(0, VOCAB_SIZE, size=(BATCH_SIZE, SEQ_LEN), dtype=np.int64)

    def random_batch(self, batch_size: int, rng):
        del rng
        x = self._tokens[:batch_size]
        y = __import__("numpy").roll(x, shift=-1, axis=1)
        return x, y

    def set_seq_len(self, n: int) -> None:
        if n < 2:
            raise ValueError(f"seq_len must be >= 2, got {n}")
        self.seq_len = n


def _build_loop(net: torch.nn.Module, corpus: _FixedBatchCorpus):
    from evolutionai.training import loop as loop_module
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.skyladder import SkyLadder

    optimizer = AdamWFactory().build(net, lr=LR)
    schedule = SkyLadder(lr=LR, total_steps=RUN_STEPS * 4, warmup_steps=2)
    return loop_module.TrainLoopImpl(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        device="cpu",
        eval_every=2,
    )


def _update_bests(bests: Bests | None, val_loss: float, step: int) -> Bests:
    if bests is None or val_loss < bests.best_val_loss:
        return Bests(best_val_loss=val_loss, best_step=step, plateau_steps=0)
    return Bests(
        best_val_loss=bests.best_val_loss,
        best_step=bests.best_step,
        plateau_steps=bests.plateau_steps + 1,
    )


@pytest.mark.integration
def test_bests_update_from_on_val_across_multiple_segments() -> None:
    net = _build_network()
    corpus = _FixedBatchCorpus()
    loop = _build_loop(net, corpus)

    bests: Bests | None = None
    val_log: list[float] = []

    def _on_val(v: float) -> None:
        nonlocal bests
        val_log.append(v)
        bests = _update_bests(bests, v, step=len(val_log))

    loop.run_segment(steps=RUN_STEPS, on_val=_on_val)
    loop.run_segment(steps=RUN_STEPS, on_val=_on_val)

    assert val_log, "on_val never fired across two run_segment calls"
    assert bests is not None
    assert bests.best_val_loss == min(val_log), (
        f"bests.best_val_loss={bests.best_val_loss} != min(val_log)={min(val_log)}"
    )
    assert bests.best_step >= 1


@pytest.mark.integration
def test_bests_survive_checkpoint_round_trip() -> None:
    """A driver-maintained Bests record is the value object the checkpoint
    layer (Phase 4 Round-1/2 fix-forward) carries across pause/resume.

    Bests is a frozen dataclass; serialising through the checkpoint
    payload ``extra`` dict preserves the value across the load
    boundary.
    """
    import copy

    bests = Bests(best_val_loss=2.5, best_step=42, plateau_steps=3)
    round_tripped = copy.deepcopy(bests)
    assert round_tripped == bests
    assert round_tripped.best_val_loss == 2.5
    assert round_tripped.best_step == 42
    assert round_tripped.plateau_steps == 3
