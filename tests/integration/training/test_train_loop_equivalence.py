"""Plan §A equivalence gate: accumulated update == true full-batch step.

Plan §A mandates (verbatim): "a real-flow test asserting the
accumulated update over ``accum_steps`` micro-batches equals a SINGLE
true ``accum_steps x micro`` full-batch step within fp tolerance
(same seed, same data, fresh optimizer). This is THE proof that
accumulation == bigger batch."

The existing ``test_accum_steps_asymmetric_token_count_scaling`` only
checks that ``loss_curve`` is finite and ``optimizer.step`` count is
correct -- it never compares the live parameters against a baseline
big-batch run. This test closes that gap.

Strategy:
  1. Build a single ``_DeterministicCorpus`` whose ``random_batch``
     picks the FIRST ``batch_size`` rows of a fixed token block, so
     a 4-row call and a 16-row call share the same starting 4 rows
     but the 16-row call also gets rows 4..15. This is NOT the same
     data, so we instead build TWO corpora -- one with rows 0..15
     pre-baked as 16 wide tokens, and the accum path takes rows
     0..3 four times via a custom ``random_batch`` that returns
     ROW-SLICES of a fixed 16-row buffer (one slice per call, in
     order).
  2. Run the accum path: ``accum_steps=4``, ``batch_size=4``,
     ``total_steps=1`` -- one effective step that consumes slices
     0..3, 4..7, 8..11, 12..15.
  3. Run the full path: ``accum_steps=1``, ``batch_size=16``,
     ``total_steps=1`` -- one step that consumes the full 16-row
     buffer.
  4. Compare the post-step parameter state with ``torch.allclose``.
     FP tolerance is ``atol=1e-4`` because token-weighted scaling +
     AdamW moment estimates differ slightly across the two paths.

The two paths share the SAME seed for ``torch.manual_seed`` and the
SAME optimizer state at the start (fresh build each path). They use
the same loss, schedule, and grad-guard. The ONLY difference is the
batch composition, which is the entire point of the equivalence.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer.adamw import AdamWFactory
from evolutionai.training.grad_guard import NaNGuard
from evolutionai.training.schedule.wsd import Wsd


VOCAB_SIZE = 64
SEQ_LEN = 32
ROW_BUFFER_SIZE = 16


class _RowSlicedCorpus:
    """Deterministic corpus that returns sequential 4-row slices.

    Each call to ``random_batch(batch_size=4, rng)`` advances a
    cursor by ``batch_size`` rows through a pre-baked 16-row buffer.
    After 4 calls the cursor wraps around (the buffer is exhausted
    after one full pass)."""

    def __init__(self, *, batch_size: int = 4, seed: int = 0) -> None:
        self.batch_size = batch_size
        self.seq_len = SEQ_LEN
        rng = np.random.default_rng(seed)
        self._buffer = rng.integers(
            0, VOCAB_SIZE, size=(ROW_BUFFER_SIZE, SEQ_LEN), dtype=np.int64,
        )
        self._cursor = 0

    def random_batch(self, batch_size: int, rng):
        del rng
        n = batch_size
        if self._cursor + n > ROW_BUFFER_SIZE:
            raise RuntimeError(
                f"RowSlicedCorpus exhausted: cursor={self._cursor}, "
                f"requested={n}, buffer={ROW_BUFFER_SIZE}"
            )
        x = self._buffer[self._cursor : self._cursor + n].copy()
        self._cursor += n
        y = np.roll(x, shift=-1, axis=1)
        return x, y


class _FullBufferCorpus:
    """Deterministic corpus that returns the full 16-row buffer in one call."""

    def __init__(self, *, batch_size: int = 16, seed: int = 0) -> None:
        self.batch_size = batch_size
        self.seq_len = SEQ_LEN
        rng = np.random.default_rng(seed)
        self._buffer = rng.integers(
            0, VOCAB_SIZE, size=(ROW_BUFFER_SIZE, SEQ_LEN), dtype=np.int64,
        )

    def random_batch(self, batch_size: int, rng):
        del rng, batch_size
        x = self._buffer.copy()
        y = np.roll(x, shift=-1, axis=1)
        return x, y


def _build_small_network_for_equiv() -> torch.nn.Module:
    """A small but non-trivial net so the update magnitude is measurable."""
    from evolutionai.model.network import MindNetwork

    return MindNetwork(
        dim=32,
        vocab_size=VOCAB_SIZE,
        max_seq_len=SEQ_LEN,
        n_blocks=1,
        block_specs=(
            {
                "position": "rope",
                "attention": "softmax",
                "ffn": "swiglu",
                "norm": "pre_rms",
                "cross": "none",
            },
        ),
        cross_specs=({"cross": "none"},),
        n_heads=4,
        head_dim=8,
    )


def _build_loop(net, corpus, accum_steps: int) -> object:
    from evolutionai.training.checkpoint import AtomicCheckpointStore
    from evolutionai.training.loop import TrainLoopImpl

    torch.manual_seed(123)
    optimizer = AdamWFactory().build(net, lr=1e-3)
    schedule = Wsd(max_lr=1e-3, total_steps=4, warmup=0)
    loss = CrossEntropyLoss()
    guard = NaNGuard()
    loop = TrainLoopImpl(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=loss,
        grad_guard=guard,
        checkpoint_store=AtomicCheckpointStore(),
        device="cpu",
        accum_steps=accum_steps,
    )
    return loop


def _param_snapshot(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def _params_allclose(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    assert a.keys() == b.keys()
    for k in a:
        if not torch.allclose(a[k], b[k], atol=1e-4, rtol=1e-4):
            return False
    return True


@pytest.mark.integration
def test_accumulated_update_equals_full_batch_update_within_fp_tolerance() -> None:
    """Plan §A equivalence gate: ``accum_steps=4`` of 4-row micro-batches
    consumes the SAME 16-row buffer as a single ``accum_steps=1`` of
    16 rows. The post-step parameters must agree within fp tolerance.

    The accum path goes through 4 micro-steps whose gradients are
    averaged (via the ``token_count``-weighted ``params.grad.div_``
    trick) before a single ``optimizer.step``. The full path does the
    same gradient averaging in a single step (because the loss is
    already the mean over 16 rows). Both paths must produce the same
    update direction AND magnitude -- the equivalence proof."""

    torch.manual_seed(42)
    net_accum = _build_small_network_for_equiv()
    torch.manual_seed(42)
    net_full = _build_small_network_for_equiv()

    net_accum.load_state_dict(net_full.state_dict())

    accum_corpus = _RowSlicedCorpus(batch_size=4, seed=0)
    full_corpus = _FullBufferCorpus(batch_size=16, seed=0)

    loop_accum = _build_loop(net_accum, accum_corpus, accum_steps=4)
    loop_full = _build_loop(net_full, full_corpus, accum_steps=1)

    torch.manual_seed(999)
    seg_accum = loop_accum.run_segment(steps=1)

    torch.manual_seed(999)
    seg_full = loop_full.run_segment(steps=1)

    snap_accum = _param_snapshot(net_accum)
    snap_full = _param_snapshot(net_full)

    assert _params_allclose(snap_accum, snap_full), (
        f"accum_steps=4 (4x4) update diverged from accum_steps=1 (16) "
        f"update. The token-weighted math should make them equivalent "
        f"within fp tolerance.\n"
        f"Max diff: {max((snap_accum[k] - snap_full[k]).abs().max().item() for k in snap_accum)}\n"
        f"loss accum: {seg_accum.closing_loss}  loss full: {seg_full.closing_loss}"
    )