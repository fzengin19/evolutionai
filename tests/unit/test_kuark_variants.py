"""Faz 4 unit tests — all 16 kuark options instantiate and forward cleanly.

Master plan §17 Faz 4 exit:
  - "16 kuark seçeneği (4 eksen × 4) hepsi forward yapabiliyor."

For each axis we build a tiny block holding that option (with the V0
defaults filling the other axes) and run a CPU forward to confirm shape
and finiteness. GPU tests are not required here — Faz 1's smoke already
covers the device path.

`latent` is a known stub raising NotImplementedError (master plan §5.1
keeps it in the pool with a "ships in a later faz" note); the test asserts
the stub raises rather than silently failing.
"""
from __future__ import annotations

import pytest
import torch

from mind.model.block import AXES, Block

DIM = 128
N_HEADS = 4
HEAD_DIM = 32
FFN_HIDDEN = DIM * 3
MAX_SEQ_LEN = 64
BATCH = 2
SEQ = 32

# Default config for the axes we are *not* exercising in any one test.
DEFAULT_AXES = {
    "position_kind": "kerple",
    "attention_kind": "softmax",
    "ffn_kind": "swiglu",
    "norm_kind": "pre_rms",
}


def _make_block(**overrides):
    kwargs = {
        "dim": DIM,
        "n_heads": N_HEADS,
        "head_dim": HEAD_DIM,
        "ffn_hidden": FFN_HIDDEN,
        "max_seq_len": MAX_SEQ_LEN,
        "n_layers_hint": 4,
        **DEFAULT_AXES,
        **overrides,
    }
    return Block(**kwargs)


def _run_forward(block):
    x = torch.randn(BATCH, SEQ, DIM)
    out = block(x)
    assert out.shape == (BATCH, SEQ, DIM)
    assert torch.isfinite(out).all(), f"non-finite output from {block.kuark_config}"
    return out


@pytest.mark.parametrize("option", AXES["position"])
def test_position_axis_forward(option):
    if option == "latent":
        with pytest.raises(NotImplementedError):
            _make_block(position_kind=option)
        return
    block = _make_block(position_kind=option)
    assert block.kuark_config["position"] == option
    _run_forward(block)


@pytest.mark.parametrize("option", AXES["attention"])
def test_attention_axis_forward(option):
    block = _make_block(attention_kind=option)
    assert block.kuark_config["attention"] == option
    _run_forward(block)


@pytest.mark.parametrize("option", AXES["ffn"])
def test_ffn_axis_forward(option):
    block = _make_block(ffn_kind=option)
    assert block.kuark_config["ffn"] == option
    _run_forward(block)


@pytest.mark.parametrize("option", AXES["norm"])
def test_norm_axis_forward(option):
    block = _make_block(norm_kind=option)
    assert block.kuark_config["norm"] == option
    _run_forward(block)


def test_axes_registry_counts_match_master_plan():
    # §5: 4 options per axis, 5 axes (cross_layer expands in Faz 11).
    assert len(AXES["position"]) == 4
    assert len(AXES["attention"]) == 4
    assert len(AXES["ffn"]) == 4
    assert len(AXES["norm"]) == 4
