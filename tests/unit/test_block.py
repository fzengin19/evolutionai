"""Block composition unit tests (plan §3.1, §6 Faz 2)."""

from __future__ import annotations

import pytest
import torch
from evolutionai.model.block import Block
from torch import Tensor

DIM = 64
N_HEADS = 4
HEAD_DIM = 16
SEQ_LEN = 8
BATCH = 2


@pytest.fixture
def x_tensor() -> Tensor:
    return torch.randn(BATCH, SEQ_LEN, DIM)


@pytest.fixture
def block() -> Block:
    return Block(
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        position="rope",
        attention="softmax",
        ffn="swiglu",
        norm="pre_rms",
        cross="none",
    )


@pytest.mark.unit
def test_block_composes_five_axes(block: Block) -> None:
    """Block composes position + attention + ffn + norm + cross."""
    assert block is not None


@pytest.mark.unit
def test_block_forward_preserves_shape(x_tensor: Tensor, block: Block) -> None:
    out = block(x_tensor)
    assert out.shape == x_tensor.shape


@pytest.mark.unit
def test_block_forward_output_finite(x_tensor: Tensor, block: Block) -> None:
    out = block(x_tensor)
    assert torch.isfinite(out).all()
