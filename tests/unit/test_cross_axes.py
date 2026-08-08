"""Cross-axis unit tests (plan §3.1, §6 Faz 2).

CRITICAL: every CrossConnection must satisfy the IDENTITY CONTRACT at
initialisation — forward(x, prior) == x. This guarantees that
inserting a cross-connection is function-preserving at step 0 (plan
§3.1).
"""

from __future__ import annotations

import pytest
import torch
from evolutionai.model.axes.cross import (
    HyperCross,
    MultiSkipCross,
    NoneCross,
    SingleSkipCross,
)
from torch import Tensor

DIM = 64
BATCH = 2
SEQ_LEN = 8
N_PRIOR = 3  # number of prior-block tensors


@pytest.fixture
def x_tensor() -> Tensor:
    return torch.randn(BATCH, SEQ_LEN, DIM)


@pytest.fixture
def prior_tensors() -> list[Tensor]:
    return [torch.randn(BATCH, SEQ_LEN, DIM) for _ in range(N_PRIOR)]


@pytest.mark.unit
@pytest.mark.parametrize("cross_cls", [NoneCross, SingleSkipCross, MultiSkipCross, HyperCross])
def test_forward_preserves_shape(
    x_tensor: Tensor, prior_tensors: list[Tensor], cross_cls: type
) -> None:
    """Cross.forward(x, prior).shape == x.shape."""
    cross = cross_cls(dim=DIM)
    out = cross(x_tensor, prior_tensors)
    assert out.shape == x_tensor.shape


@pytest.mark.unit
@pytest.mark.parametrize("cross_cls", [NoneCross, SingleSkipCross, MultiSkipCross, HyperCross])
def test_forward_output_finite(
    x_tensor: Tensor, prior_tensors: list[Tensor], cross_cls: type
) -> None:
    """Cross.forward output contains no NaN/Inf."""
    cross = cross_cls(dim=DIM)
    out = cross(x_tensor, prior_tensors)
    assert torch.isfinite(out).all()


@pytest.mark.unit
@pytest.mark.parametrize("cross_cls", [NoneCross, SingleSkipCross, MultiSkipCross, HyperCross])
def test_identity_at_init(x_tensor: Tensor, prior_tensors: list[Tensor], cross_cls: type) -> None:
    """IDENTITY CONTRACT: forward(x, prior) == x at init time.

    The cross-connection must contribute zero at step 0 so that
    inserting it into an existing model is function-preserving.
    """
    cross = cross_cls(dim=DIM)
    out = cross(x_tensor, prior_tensors)
    assert torch.allclose(out, x_tensor, atol=1e-5), (
        f"{cross_cls.__name__} violates identity contract"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "cross_cls,expected_kind",
    [
        (NoneCross, "none"),
        (SingleSkipCross, "single_skip"),
        (MultiSkipCross, "multi_skip"),
        (HyperCross, "hyper"),
    ],
)
def test_kuark_kind_class_attr(cross_cls: type, expected_kind: str) -> None:
    """Each Cross exposes a kuark_kind class attribute."""
    assert hasattr(cross_cls, "kuark_kind")
    assert cross_cls.kuark_kind == expected_kind


@pytest.mark.unit
def test_isinstance_cross_connection_abc() -> None:
    from evolutionai.core.interfaces.axes import CrossConnection as ABC

    for cls in (NoneCross, SingleSkipCross, MultiSkipCross, HyperCross):
        assert issubclass(cls, ABC)


@pytest.mark.unit
def test_axis_re_export_present() -> None:
    """The model.axes.cross.base module re-exports CrossAxis = CrossConnection."""
    from evolutionai.core.interfaces.axes import CrossConnection as C
    from evolutionai.model.axes.cross import CrossAxis as P

    assert P is C
