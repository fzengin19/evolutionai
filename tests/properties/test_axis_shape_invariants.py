"""Axis shape-preservation invariants (plan §6 Faz 2).

Property tests assert that for any reasonable input shape, every
eager axis preserves the input shape. Backstop for the unit tests.
"""

from __future__ import annotations

import pytest
import torch
from evolutionai.model.axes.attention import MambaAttention, ReLU2Attention, SoftmaxAttention
from evolutionai.model.axes.ffn import SwiGLU, VanillaFFN
from evolutionai.model.axes.position import (
    KerplePosition,
    LatentPosition,
    NoPEPosition,
    RoPEPosition,
)
from hypothesis import given, settings
from hypothesis import strategies as st

HEAD_DIMS = [16, 32]
N_HEADS = [2, 4]
SEQ_LENS = [4, 8, 16]


@st.composite
def _position_inputs(draw: st.DrawFn) -> tuple[int, int, int, int]:
    head_dim = draw(st.sampled_from(HEAD_DIMS))
    n_heads = draw(st.sampled_from(N_HEADS))
    seq_len = draw(st.sampled_from(SEQ_LENS))
    batch = draw(st.integers(min_value=1, max_value=4))
    return head_dim, n_heads, seq_len, batch


@pytest.mark.properties
@given(spec=_position_inputs())
@settings(max_examples=20, deadline=None)
def test_position_encodings_preserve_shape(spec: tuple[int, int, int, int]) -> None:
    head_dim, n_heads, seq_len, batch = spec
    dim = n_heads * head_dim
    x = torch.randn(batch, seq_len, dim)
    for cls in (RoPEPosition, NoPEPosition, KerplePosition, LatentPosition):
        axis = cls(dim=dim, n_heads=n_heads, head_dim=head_dim)
        out = axis.encode(x)
        assert out.shape == x.shape, f"{cls.__name__} broke shape"


@pytest.mark.properties
@given(spec=_position_inputs())
@settings(max_examples=20, deadline=None)
def test_attention_preserves_shape(spec: tuple[int, int, int, int]) -> None:
    head_dim, n_heads, seq_len, batch = spec
    dim = n_heads * head_dim
    q = torch.randn(batch, n_heads, seq_len, head_dim)
    position = torch.randn(batch, seq_len, dim)
    for cls in (SoftmaxAttention, ReLU2Attention, MambaAttention):
        attn = cls(dim=dim, n_heads=n_heads, head_dim=head_dim)
        out = attn(q, position)
        assert out.shape == q.shape, f"{cls.__name__} broke shape"


@pytest.mark.properties
@given(spec=_position_inputs())
@settings(max_examples=20, deadline=None)
def test_ffn_preserves_shape(spec: tuple[int, int, int, int]) -> None:
    head_dim, n_heads, seq_len, batch = spec
    dim = n_heads * head_dim
    hidden = dim * 4
    x = torch.randn(batch, seq_len, dim)
    for cls in (SwiGLU, VanillaFFN):
        ffn = cls(dim=dim, hidden_dim=hidden)
        out = ffn(x)
        assert out.shape == x.shape, f"{cls.__name__} broke shape"
