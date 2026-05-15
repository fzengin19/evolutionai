"""Faz 7 unit tests — per-layer signal collector."""
from __future__ import annotations

import math

import pytest
import torch

from mind.config import MODEL
from mind.model.mind_model import MindModel
from mind.signals.collector import (
    LayerSignalCollector,
    LayerSignals,
    SignalSnapshot,
    layer_target_distribution,
)


SEED = 12345


def _tiny_model() -> MindModel:
    torch.manual_seed(SEED)
    return MindModel(
        vocab_size=64, dim=16, n_layers=3, n_heads=2, head_dim=8, ffn_mult=2,
        max_seq_len=32, tied_embeddings=True,
    )


def _forward_backward(model, x, y):
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), y.reshape(-1)
    )
    loss.backward()
    return loss


# ---------------------------------------------------------------------------
# LayerSignals
# ---------------------------------------------------------------------------


def test_layer_signals_default_nan():
    s = LayerSignals(layer_idx=2)
    assert s.layer_idx == 2
    assert math.isnan(s.attn_entropy)
    assert math.isnan(s.grad_norm)
    assert math.isnan(s.saturation)


def test_diagnostic_stress_ignores_nans():
    s = LayerSignals(layer_idx=0, attn_entropy=float("nan"), saturation=float("nan"))
    # All inputs nan → returns 0 (no stress signal)
    assert s.diagnostic_stress() == 0.0


def test_diagnostic_stress_low_entropy_adds_stress():
    s = LayerSignals(layer_idx=0, attn_entropy=0.1, saturation=0.0)
    # 1.0 - 0.1 = 0.9 stress from entropy
    assert s.diagnostic_stress() == pytest.approx(0.9, abs=1e-6)


def test_diagnostic_stress_high_saturation_adds_stress():
    s = LayerSignals(layer_idx=0, attn_entropy=1.0, saturation=0.5)
    # entropy stress = 0 (e=1.0), saturation = 0.5
    assert s.diagnostic_stress() == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


def test_snapshot_by_index_returns_layer():
    snap = SignalSnapshot(step=100, layers=[
        LayerSignals(0, 0.5, 1.0, 0.1),
        LayerSignals(1, 0.6, 1.1, 0.2),
    ])
    assert snap.by_index(1).layer_idx == 1
    assert snap.by_index(99) is None


def test_snapshot_to_dict_round_trip():
    snap = SignalSnapshot(step=42, layers=[LayerSignals(0, 0.5, 1.0, 0.1)])
    d = snap.to_dict()
    assert d["step"] == 42
    assert d["layers"][0]["layer_idx"] == 0
    assert d["layers"][0]["attn_entropy"] == 0.5


# ---------------------------------------------------------------------------
# LayerSignalCollector — hook lifecycle
# ---------------------------------------------------------------------------


def test_collector_start_attaches_hooks():
    model = _tiny_model()
    c = LayerSignalCollector(model)
    assert len(c._hooks) == 0
    c.start()
    # 3 layers × (1 attn + 1 ffn) = 6 hooks
    assert len(c._hooks) == 6
    c.stop()
    assert len(c._hooks) == 0


def test_collector_double_start_no_op():
    """Starting an already-started collector should not duplicate hooks."""
    model = _tiny_model()
    c = LayerSignalCollector(model)
    c.start()
    c.start()
    assert len(c._hooks) == 6     # not 12
    c.stop()


def test_collector_stop_is_idempotent():
    model = _tiny_model()
    c = LayerSignalCollector(model)
    c.start()
    c.stop()
    c.stop()    # should not crash


def test_collector_forward_fills_buffers():
    model = _tiny_model()
    c = LayerSignalCollector(model)
    c.start()
    x = torch.randint(0, 64, (4, 16))
    with torch.no_grad():
        _ = model(x)
    # After one forward, each layer has 1 sample for entropy + saturation
    for i in range(3):
        assert c._attn_entropy_count.get(i, 0) == 1
        assert c._saturation_count.get(i, 0) == 1
    c.stop()


def test_collector_reset_clears_buffers():
    model = _tiny_model()
    c = LayerSignalCollector(model)
    c.start()
    x = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        _ = model(x)
    assert c._attn_entropy_count[0] == 1
    c.reset()
    assert c._attn_entropy_count == {}
    assert c._saturation_count == {}
    c.stop()


def test_collector_snapshot_after_forward_returns_finite_entropy_and_sat():
    model = _tiny_model()
    c = LayerSignalCollector(model)
    c.start()
    x = torch.randint(0, 64, (4, 16))
    with torch.no_grad():
        _ = model(x)
    snap = c.snapshot(step=100)
    assert snap.step == 100
    assert len(snap.layers) == 3
    for s in snap.layers:
        assert math.isfinite(s.attn_entropy)
        assert math.isfinite(s.saturation)
        # grad_norm is nan because we didn't run backward
        assert math.isnan(s.grad_norm)
    c.stop()


def test_collector_grad_norm_finite_after_backward():
    model = _tiny_model()
    c = LayerSignalCollector(model)
    c.start()
    x = torch.randint(0, 64, (4, 16))
    y = torch.randint(0, 64, (4, 16))
    _forward_backward(model, x, y)
    snap = c.snapshot(step=200)
    for s in snap.layers:
        assert math.isfinite(s.grad_norm)
        assert s.grad_norm > 0  # non-trivial gradient
    c.stop()


def test_collector_no_op_when_disabled():
    """Hooks fire but `_enabled=False` skips bookkeeping → no signal accumulated."""
    model = _tiny_model()
    c = LayerSignalCollector(model)
    c.start()
    c._enabled = False
    x = torch.randint(0, 64, (4, 16))
    with torch.no_grad():
        _ = model(x)
    assert c._attn_entropy_count == {}
    c.stop()


def test_collector_caps_buffer_size():
    """Don't grow buffers without bound — `max_window_batches` caps them."""
    model = _tiny_model()
    c = LayerSignalCollector(model, max_window_batches=3)
    c.start()
    x = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        for _ in range(10):
            _ = model(x)
    for i in range(3):
        # Buffer per layer should saturate at the cap
        assert c._attn_entropy_count[i] == 3
        assert c._saturation_count[i] == 3
    c.stop()


def test_collector_handles_model_without_blocks():
    """A model that doesn't have `.blocks` should not crash the collector."""
    class Bare(torch.nn.Module):
        def forward(self, x):
            return x
    m = Bare()
    c = LayerSignalCollector(m)
    c.start()    # should not crash
    snap = c.snapshot(step=0)
    assert snap.layers == []
    c.stop()


# ---------------------------------------------------------------------------
# layer_target_distribution
# ---------------------------------------------------------------------------


def test_target_distribution_uniform_on_empty_or_zero_stress():
    snap = SignalSnapshot(step=0, layers=[LayerSignals(i) for i in range(4)])
    probs = layer_target_distribution(snap)
    assert len(probs) == 4
    for p in probs:
        assert p == pytest.approx(0.25, abs=1e-6)


def test_target_distribution_sums_to_one():
    snap = SignalSnapshot(step=0, layers=[
        LayerSignals(0, attn_entropy=0.3, grad_norm=1.0, saturation=0.1),
        LayerSignals(1, attn_entropy=0.6, grad_norm=2.0, saturation=0.2),
        LayerSignals(2, attn_entropy=0.9, grad_norm=0.5, saturation=0.0),
    ])
    probs = layer_target_distribution(snap)
    assert sum(probs) == pytest.approx(1.0, abs=1e-6)


def test_target_distribution_prefers_stressed_layer():
    """Higher stress → higher probability."""
    snap = SignalSnapshot(step=0, layers=[
        LayerSignals(0, attn_entropy=0.95, grad_norm=0.1, saturation=0.01),   # healthy
        LayerSignals(1, attn_entropy=0.10, grad_norm=2.0, saturation=0.30),   # stressed
    ])
    probs = layer_target_distribution(snap)
    assert probs[1] > probs[0]


def test_target_distribution_empty_snapshot():
    snap = SignalSnapshot(step=0, layers=[])
    probs = layer_target_distribution(snap)
    assert probs == []
