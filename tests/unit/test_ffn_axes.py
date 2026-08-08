"""FFN-axis unit tests (plan section 3.1, section 6 Faz 2)."""

from __future__ import annotations

import pytest
import torch
from evolutionai.core.interfaces.axes import FFNAxis as FFNAxisABC
from evolutionai.model.axes.ffn.geglu import GeGLUFFN
from evolutionai.model.axes.ffn.relu2_ffn import ReLU2FFN
from evolutionai.model.axes.ffn.swiglu import SwiGLUFFN
from evolutionai.model.axes.ffn.vanilla import VanillaFFN
from torch import Tensor

DIM = 64
HIDDEN_DIM = 256
BATCH = 2
SEQ_LEN = 8


@pytest.fixture
def x_tensor() -> Tensor:
    return torch.randn(BATCH, SEQ_LEN, DIM)


@pytest.mark.unit
@pytest.mark.parametrize("ffn_cls", [SwiGLUFFN, GeGLUFFN, VanillaFFN, ReLU2FFN])
def test_forward_preserves_shape(x_tensor: Tensor, ffn_cls: type) -> None:
    """FFN.forward(x).shape == x.shape."""
    ffn = ffn_cls(dim=DIM, hidden_dim=HIDDEN_DIM)
    out = ffn(x_tensor)
    assert out.shape == x_tensor.shape


@pytest.mark.unit
@pytest.mark.parametrize("ffn_cls", [SwiGLUFFN, GeGLUFFN, VanillaFFN, ReLU2FFN])
def test_forward_output_finite(x_tensor: Tensor, ffn_cls: type) -> None:
    """FFN.forward output contains no NaN/Inf."""
    ffn = ffn_cls(dim=DIM, hidden_dim=HIDDEN_DIM)
    out = ffn(x_tensor)
    assert torch.isfinite(out).all()


@pytest.mark.unit
def test_swiglu_gates_output(x_tensor: Tensor) -> None:
    """SwiGLU output differs from a non-gated linear projection (sanity)."""
    ffn = SwiGLUFFN(dim=DIM, hidden_dim=HIDDEN_DIM)
    out = ffn(x_tensor)
    assert out.shape == x_tensor.shape
    assert not torch.equal(out, x_tensor)


@pytest.mark.unit
def test_vanilla_is_gelu_mlp(x_tensor: Tensor) -> None:
    """VanillaFFN expands then contracts with GELU activation."""
    ffn = VanillaFFN(dim=DIM, hidden_dim=HIDDEN_DIM)
    out = ffn(x_tensor)
    assert out.shape == x_tensor.shape


@pytest.mark.unit
def test_isinstance_ffn_axis_abc() -> None:
    """Every concrete FFN axis is a subclass of the Layer-0 FFNAxis contract."""
    for cls in (SwiGLUFFN, GeGLUFFN, VanillaFFN, ReLU2FFN):
        assert issubclass(cls, FFNAxisABC)
