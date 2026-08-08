"""Norm-axis unit tests (plan §3.1, §6 Faz 2)."""

from __future__ import annotations

import pytest
import torch
from evolutionai.model.axes.norm import (
    DeepNorm,
    NormAxis,
    PostRMSNorm,
    PreRMSNorm,
    SandwichNorm,
)
from torch import Tensor

DIM = 64
N_HEADS = 4
HEAD_DIM = 16
BATCH = 2
SEQ_LEN = 8


@pytest.fixture
def x_tensor() -> Tensor:
    return torch.randn(BATCH, SEQ_LEN, DIM)


@pytest.fixture
def position() -> Tensor:
    return torch.randn(BATCH, SEQ_LEN, DIM)


@pytest.mark.unit
@pytest.mark.parametrize("norm_cls", [PreRMSNorm, PostRMSNorm, SandwichNorm, DeepNorm])
def test_forward_preserves_shape(x_tensor: Tensor, position: Tensor, norm_cls: type) -> None:
    """Norm.forward(x, position).shape == x.shape."""
    norm = norm_cls(dim=DIM)
    out = norm(x_tensor, position)
    assert out.shape == x_tensor.shape


@pytest.mark.unit
@pytest.mark.parametrize("norm_cls", [PreRMSNorm, PostRMSNorm, SandwichNorm, DeepNorm])
def test_forward_output_finite(x_tensor: Tensor, position: Tensor, norm_cls: type) -> None:
    """Norm output contains no NaN/Inf."""
    norm = norm_cls(dim=DIM)
    out = norm(x_tensor, position)
    assert torch.isfinite(out).all()


@pytest.mark.unit
def test_isinstance_norm_axis_abc() -> None:
    """All four norm variants must subclass the Layer-0 NormStrategy ABC."""
    for cls in (PreRMSNorm, PostRMSNorm, SandwichNorm, DeepNorm):
        assert issubclass(cls, NormAxis)


@pytest.mark.unit
def test_pre_rms_normalises_then_residuals(x_tensor: Tensor, position: Tensor) -> None:
    """PreRMS: RMSNorm(x + position).shape == x.shape."""
    norm = PreRMSNorm(dim=DIM)
    out = norm(x_tensor, position)
    assert out.shape == x_tensor.shape
    # RMS-normalised output magnitude should be on the order of input magnitude.
    assert out.abs().mean().item() > 0
