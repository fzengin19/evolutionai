"""Faz A1: LayerSignalCollector → CandidateSnapshot adapter.

Plan §4.4 + Remediation §3.A1: the live collector and the candidate pipeline
use the same name 'SignalSnapshot' for two different shapes. The adapter
`snapshot_for_candidates` projects the live per-layer view onto the
dict-keyed-by-layer form the dispatcher / topology bias consume.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from mind.signals.candidates import SignalSnapshot as CandidateSnapshot
from mind.signals.collector import LayerSignalCollector


class _FakeAttn(nn.Module):
    def forward(self, x):
        return x * 0.5


class _FakeFFN(nn.Module):
    def forward(self, x):
        return x.tanh()


class _FakeStrategy(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _FakeAttn()
        self.ffn = _FakeFFN()

    def forward(self, x):
        return self.ffn(self.attn(x))


class _FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.strategy = _FakeStrategy()
        self.weight = nn.Parameter(torch.randn(4, 4))

    def forward(self, x):
        return self.strategy(x)


class _FakeModel(nn.Module):
    def __init__(self, n: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList([_FakeBlock() for _ in range(n)])

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x


def test_adapter_returns_candidate_snapshot_shape():
    model = _FakeModel(n=3)
    collector = LayerSignalCollector(model)
    collector.start()
    # Feed a few forwards so attention/FFN hooks fill the buffers.
    for _ in range(4):
        x = torch.randn(2, 8, 4, requires_grad=True)
        out = model(x)
        out.sum().backward()
    snap = collector.snapshot_for_candidates(
        step=100, val_loss=3.5, train_loss=3.2,
    )
    collector.stop()

    assert isinstance(snap, CandidateSnapshot)
    assert snap.step == 100
    assert snap.val_loss == 3.5
    assert snap.train_loss == 3.2
    # Each dict keyed by layer_idx, all values float and finite.
    assert set(snap.per_layer_entropy.keys()) <= {0, 1, 2}
    assert set(snap.per_layer_saturation.keys()) <= {0, 1, 2}
    assert set(snap.per_layer_grad_norm.keys()) <= {0, 1, 2}
    for vals in (snap.per_layer_entropy, snap.per_layer_grad_norm, snap.per_layer_saturation):
        for v in vals.values():
            assert math.isfinite(v), f"non-finite slipped into dict: {v}"


def test_adapter_drops_nan_entries():
    """No hooks fired → all per-layer fields NaN; adapter returns empty dicts."""
    model = _FakeModel(n=2)
    collector = LayerSignalCollector(model)
    # Note: NOT calling start() — hooks never attach, buffers stay empty.
    snap = collector.snapshot_for_candidates(
        step=1, val_loss=float("nan"), train_loss=float("nan"),
    )
    assert isinstance(snap, CandidateSnapshot)
    # entropy / saturation buffers are empty → all NaN → adapter drops them.
    assert snap.per_layer_entropy == {}
    assert snap.per_layer_saturation == {}
    # grad_norm reads from param.grad; no backward called → also NaN → dropped.
    assert snap.per_layer_grad_norm == {}


def test_adapter_consumed_by_topology_target_candidates():
    """End-to-end: adapter output → topology_target_candidates returns ranked list."""
    from mind.signals.candidates import topology_target_candidates

    model = _FakeModel(n=4)
    collector = LayerSignalCollector(model)
    collector.start()
    for _ in range(4):
        x = torch.randn(2, 8, 4, requires_grad=True)
        out = model(x)
        out.sum().backward()
    snap = collector.snapshot_for_candidates(
        step=50, val_loss=3.0, train_loss=2.8,
    )
    collector.stop()

    targets = topology_target_candidates(snap, top_k=2)
    # Must return at most top_k layer indices, all within blocks range, all >= min_layer=1.
    assert len(targets) <= 2
    for t in targets:
        assert 1 <= t < 4
