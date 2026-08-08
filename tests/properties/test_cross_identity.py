"""Cross-connection identity contract (plan §3.1).

Every CrossConnection MUST be the identity at initialisation. This
property test asserts that for any (x, prior) drawn from a reasonable
distribution, forward(x, prior) == x. A failure of this test means
the cross-connection leaks its prior information at step 0, which
violates plan §3.1 and breaks the function-preserving guarantee for
mutations that introduce a new cross-layer.
"""

from __future__ import annotations

import pytest
import torch
from evolutionai.model.axes.cross import HyperCross, MultiSkipCross, NoneCross, SingleSkipCross
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor


@st.composite
def _x_and_priors(draw: st.DrawFn) -> tuple[Tensor, list[Tensor]]:
    batch = draw(st.integers(min_value=1, max_value=4))
    seq_len = draw(st.integers(min_value=1, max_value=16))
    dim = draw(st.sampled_from([16, 32, 64]))
    n_prior = draw(st.integers(min_value=1, max_value=4))
    x = torch.randn(batch, seq_len, dim)
    priors = [torch.randn(batch, seq_len, dim) for _ in range(n_prior)]
    return x, priors


@pytest.mark.properties
@given(spec=_x_and_priors())
@settings(max_examples=30, deadline=None)
def test_cross_identity_contract(spec: tuple[Tensor, list[Tensor]]) -> None:
    """Every eager cross must be the identity at init."""
    x, priors = spec
    for cls in (NoneCross, SingleSkipCross, MultiSkipCross, HyperCross):
        cross = cls(dim=x.shape[-1])
        out = cross(x, priors)
        assert torch.allclose(out, x, atol=1e-5), (
            f"{cls.__name__} violates identity contract: max diff "
            f"{(out - x).abs().max().item():.2e}"
        )
