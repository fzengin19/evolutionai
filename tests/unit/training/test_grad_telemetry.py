"""Per-block grad telemetry tests (base plan F0-6).

The metric is PARAM-NORMALIZED grad RMS (``grad_l2 / sqrt(param_count)``)
per block -- raw norms are meaningless across the hybrid base's
heterogeneous blocks. Emission rides the loop's telemetry sink on the
GRAD_TELEMETRY_EVERY (100) global-step cadence, offset-aware so the
cadence survives wall-clock slicing.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from evolutionai.core.types.kuark import KuarkConfig
from evolutionai.model.builder import ModelBuilder
from evolutionai.training.grad_guard import NaNGuard
from evolutionai.training.loop import (
    GRAD_TELEMETRY_EVERY,
    TrainLoopImpl,
    per_block_grad_rms,
)
from evolutionai.training.losses import CrossEntropyLoss
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory


@pytest.mark.unit
def test_rms_matches_direct_computation_on_heterogeneous_blocks() -> None:
    """Two blocks of very different sizes: the metric must normalise."""
    torch.manual_seed(0)
    small = nn.Linear(4, 4, bias=False)      # 16 params
    big = nn.Linear(64, 64, bias=False)      # 4096 params
    blocks = nn.ModuleList([small, big])
    for mod in (small, big):
        mod.weight.grad = torch.randn_like(mod.weight)
    rms, counts = per_block_grad_rms(blocks)
    assert counts == [16, 4096]
    for mod, got, n in zip((small, big), rms, counts):
        expected = mod.weight.grad.norm().item() / math.sqrt(n)
        assert abs(got - expected) < 1e-6 * max(expected, 1.0)
    # Equal-RMS grads must yield ~equal metric values despite the 256x
    # size gap -- the whole point of param normalisation.
    assert 0.5 < rms[0] / rms[1] < 2.0


@pytest.mark.unit
def test_blocks_without_grads_report_none() -> None:
    a = nn.Linear(4, 4, bias=False)
    b = nn.Linear(4, 4, bias=False)
    a.weight.grad = torch.ones_like(a.weight)
    rms, counts = per_block_grad_rms(nn.ModuleList([a, b]))
    assert rms[0] is not None and rms[1] is None
    assert counts == [16, 0]


_VOCAB = 64
_SEQ = 16


class _RngCorpus:
    batch_size = 2

    def random_batch(self, batch_size: int, rng: np.random.Generator):
        x = rng.integers(0, _VOCAB, size=(batch_size, _SEQ)).astype(np.int64)
        y = np.concatenate([x[:, 1:], x[:, :1]], axis=1)
        return x, y


class _RecordingSink:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def emit(self, event: dict) -> None:
        self.events.append(event)


def _build_loop(sink, offset: int = 0):
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for real-flow telemetry cadence test")
    torch.manual_seed(0)
    cfg = KuarkConfig(
        n_layers=2, dim=64, n_heads=1, head_dim=64,
        vocab_size=_VOCAB, max_seq_len=_SEQ,
    )
    net = ModelBuilder().build(cfg).to("cuda")
    opt = SFNorMuonFactory().build(net, lr=0.02, new_params=None, weight_decay=0.0)
    loop = TrainLoopImpl(
        net=net, corpus=_RngCorpus(), optimizer=opt, schedule=None,
        loss_fn=CrossEntropyLoss(), grad_guard=NaNGuard(), device="cuda",
        telemetry_sink=sink,
    )
    if offset:
        loop.set_step_offset(offset)
    return loop


@pytest.mark.unit
def test_cadence_and_schema_on_gpu() -> None:
    sink = _RecordingSink()
    loop = _build_loop(sink)
    loop.run_segment(steps=2 * GRAD_TELEMETRY_EVERY)
    grad_events = [e for e in sink.events if e.get("event") == "grad_rms_per_block"]
    assert [e["step"] for e in grad_events] == [
        GRAD_TELEMETRY_EVERY, 2 * GRAD_TELEMETRY_EVERY,
    ]
    ev = grad_events[0]
    assert set(ev) == {
        "event", "step", "block_grad_rms", "block_param_counts", "optimizer",
    }
    assert len(ev["block_grad_rms"]) == 2  # one entry per block
    assert all(v is None or v >= 0.0 for v in ev["block_grad_rms"])
    assert all(c > 0 for c in ev["block_param_counts"])
    # F0-5 metrics ride the same event (loop reads ONLY the API).
    assert set(ev["optimizer"]) == {
        "xz_rel_dist", "x_norm", "params_tracked", "current_lr",
    }
    # warmup=0 (default factory) -> eta_t is the constant committed lr.
    assert ev["optimizer"]["current_lr"] == pytest.approx(0.02)


@pytest.mark.unit
def test_cadence_is_offset_aware() -> None:
    """A wall-clock slice starting at global step 60 still emits at 100."""
    sink = _RecordingSink()
    loop = _build_loop(sink, offset=60)
    loop.run_segment(steps=50)  # global steps 61..110
    grad_events = [e for e in sink.events if e.get("event") == "grad_rms_per_block"]
    assert [e["step"] for e in grad_events] == [GRAD_TELEMETRY_EVERY]
