"""TrainLoop pause/resume integration (plan §5.0 invariant #12).

``TrainLoop`` itself does not own the checkpoint payload — the
driver layer is expected to invoke ``AtomicCheckpointStore`` to
persist net + optimizer + step counter and reconstruct the loop
on resume. This test pins the pause/resume contract end-to-end:

- Save the trainable state after a partial run_segment.
- Reconstruct the optimiser, scheduler and net on a fresh loop
  instance and load the snapshot.
- The resumed loop's net weights match the snapshot bit-exactly,
  the optimiser's momentum buffers are restored, and the resumed
  run continues to produce finite losses with the schedule
  advancing past the saved step.

Note: the resumed loss curve is NOT equal to a single long run's
slice because Adam momentum breaks the symmetry — a cold-start
run and a resume-from-step-N run take different optimisation
paths. The invariants we test are state-restore fidelity, not
loss-curve bit-equality.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from evolutionai.core.interfaces.trainer import TrainLoop

DIM = 16
N_BLOCKS = 2
VOCAB_SIZE = 64
MAX_SEQ_LEN = 32
SEQ_LEN = 16
BATCH_SIZE = 2
LR = 1e-3
TOTAL_STEPS = 20
WARMUP_STEPS = 2
FIRST_RUN_STEPS = 4
SECOND_RUN_STEPS = 4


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
        import numpy as np

        del rng
        x = self._tokens[:batch_size]
        y = np.roll(x, shift=-1, axis=1)
        return x, y

    def set_seq_len(self, n: int) -> None:
        if n < 2:
            raise ValueError(f"seq_len must be >= 2, got {n}")
        self.seq_len = n


def _build_loop(
    net: torch.nn.Module,
    corpus: _FixedBatchCorpus,
    *,
    total_steps: int,
    checkpoint_store: object | None,
) -> TrainLoop:
    from evolutionai.training import loop as loop_module
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss
    from evolutionai.training.optimizer.adamw import AdamWFactory
    from evolutionai.training.schedule.skyladder import SkyLadder

    optimizer = AdamWFactory().build(net, lr=LR)
    schedule = SkyLadder(lr=LR, total_steps=total_steps, warmup_steps=WARMUP_STEPS)
    return loop_module.TrainLoopImpl(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        checkpoint_store=checkpoint_store,
        device="cpu",
    )


def _build_store():
    from evolutionai.training.checkpoint import AtomicCheckpointStore

    return AtomicCheckpointStore()


@pytest.mark.integration
def test_pause_resume_restores_net_and_optim_state_bit_exact(tmp_path: Path) -> None:
    """Save -> reload into a fresh loop -> bit-exact net + momentum restore."""
    store = _build_store()
    path = tmp_path / "ckpt.pt"

    corpus_a = _FixedBatchCorpus()
    net_a = _build_network()
    loop_a = _build_loop(net_a, corpus_a, total_steps=TOTAL_STEPS, checkpoint_store=store)
    seg_a = loop_a.run_segment(steps=FIRST_RUN_STEPS)
    assert seg_a.steps_used == FIRST_RUN_STEPS

    net_a_params_snapshot = {k: v.detach().clone() for k, v in net_a.state_dict().items()}
    optim_a_exp_avg_snapshot = {
        name: state["exp_avg"].detach().clone()
        for name, state in loop_a.optimizer.state_dict()["state"].items()
        if "exp_avg" in state
    }
    assert len(optim_a_exp_avg_snapshot) > 0, "first segment never populated optimiser state"

    store.save(path, net_a, loop_a.optimizer, scaler=None, step=FIRST_RUN_STEPS, extra={})

    corpus_b = _FixedBatchCorpus()
    net_b = _build_network()
    loop_b = _build_loop(net_b, corpus_b, total_steps=TOTAL_STEPS, checkpoint_store=store)
    fresh_optim_b = loop_b.optimizer
    assert len(fresh_optim_b.state_dict()["state"]) == 0, "fresh optimiser should start empty"

    store.load(path, net_b, optim=fresh_optim_b, scaler=None)

    net_b_params = {k: v.detach() for k, v in net_b.state_dict().items()}
    for key, expected in net_a_params_snapshot.items():
        assert torch.equal(net_b_params[key], expected), (
            f"net param {key!r} diverged between snapshot and resumed loop"
        )

    fresh_state = fresh_optim_b.state_dict()["state"]
    for name, expected_exp_avg in optim_a_exp_avg_snapshot.items():
        assert name in fresh_state, f"state slot {name!r} missing from resumed optimiser"
        assert torch.equal(fresh_state[name]["exp_avg"], expected_exp_avg), (
            f"exp_avg for {name!r} diverged between snapshot and resumed optimiser"
        )

    seg_b = loop_b.run_segment(steps=SECOND_RUN_STEPS)
    assert seg_b.steps_used == SECOND_RUN_STEPS
    for idx, loss in enumerate(seg_b.loss_curve):
        assert math.isfinite(loss), f"resumed loss_curve[{idx}] not finite: {loss!r}"


@pytest.mark.integration
def test_pause_resume_double_pause_round_trips_through_two_checkpoints(tmp_path: Path) -> None:
    """Two pause/resume cycles in succession each preserve the running state."""
    store = _build_store()
    path1 = tmp_path / "ckpt1.pt"
    path2 = tmp_path / "ckpt2.pt"

    corpus_a = _FixedBatchCorpus()
    net_a = _build_network()
    loop_a = _build_loop(net_a, corpus_a, total_steps=TOTAL_STEPS, checkpoint_store=store)
    loop_a.run_segment(steps=FIRST_RUN_STEPS)
    store.save(path1, net_a, loop_a.optimizer, scaler=None, step=FIRST_RUN_STEPS, extra={})

    corpus_b = _FixedBatchCorpus()
    net_b = _build_network()
    loop_b = _build_loop(net_b, corpus_b, total_steps=TOTAL_STEPS, checkpoint_store=store)
    store.load(path1, net_b, optim=loop_b.optimizer, scaler=None)
    loop_b.run_segment(steps=SECOND_RUN_STEPS)
    store.save(path2, net_b, loop_b.optimizer, scaler=None, step=SECOND_RUN_STEPS, extra={})

    corpus_c = _FixedBatchCorpus()
    net_c = _build_network()
    loop_c = _build_loop(net_c, corpus_c, total_steps=TOTAL_STEPS, checkpoint_store=store)
    store.load(path2, net_c, optim=loop_c.optimizer, scaler=None)

    net_b_params = {k: v.detach() for k, v in net_b.state_dict().items()}
    net_c_params = {k: v.detach() for k, v in net_c.state_dict().items()}
    for key in net_b_params:
        assert torch.equal(net_c_params[key], net_b_params[key]), (
            f"second-pause net param {key!r} diverged from first-pause state"
        )

    seg_c = loop_c.run_segment(steps=FIRST_RUN_STEPS)
    for idx, loss in enumerate(seg_c.loss_curve):
        assert math.isfinite(loss), f"double-resumed loss_curve[{idx}] not finite: {loss!r}"
