"""Position-axis unit tests (plan §3.1, §6 Faz 2).

Tests cover the four eager impls (rope, nope, kerple, latent) -- the
complete registered set (the deferred stubs were deleted in the
base-plan F0-9 cleanup).
"""

from __future__ import annotations

import pytest
import torch
from evolutionai.model.axes.position import (
    KerplePosition,
    LatentPosition,
    NoPEPosition,
    RoPEPosition,
)
from torch import Tensor

HEAD_DIM = 32
N_HEADS = 4
DIM = N_HEADS * HEAD_DIM  # 128
SEQ_LEN = 16
BATCH = 2


@pytest.fixture
def q_tensor() -> Tensor:
    return torch.randn(BATCH, N_HEADS, SEQ_LEN, HEAD_DIM)


@pytest.fixture
def kv_tensor() -> Tensor:
    return torch.randn(BATCH, N_HEADS, SEQ_LEN, HEAD_DIM)


@pytest.mark.unit
@pytest.mark.parametrize("axis_cls", [RoPEPosition, NoPEPosition, KerplePosition, LatentPosition])
def test_encode_preserves_shape(q_tensor: Tensor, axis_cls: type) -> None:
    """encode(x).shape == x.shape for every eager impl."""
    axis = axis_cls(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    out = axis.encode(q_tensor)
    assert out.shape == q_tensor.shape


@pytest.mark.unit
@pytest.mark.parametrize("axis_cls", [RoPEPosition, NoPEPosition, KerplePosition, LatentPosition])
def test_encode_output_finite(q_tensor: Tensor, axis_cls: type) -> None:
    """encode output contains no NaN/Inf."""
    axis = axis_cls(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    out = axis.encode(q_tensor)
    assert torch.isfinite(out).all()


@pytest.mark.unit
def test_rope_rotates_pairs(q_tensor: Tensor) -> None:
    """RoPE: position 0 leaves the tensor unchanged up to sign convention."""
    axis = RoPEPosition(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    out = axis.encode(q_tensor)
    # RoPE rotates the first two components of each pair; full equality at offset=0
    # is implementation-defined, but |out| should match |x|.
    assert torch.allclose(out.norm(dim=-1), q_tensor.norm(dim=-1), atol=1e-5)


@pytest.mark.unit
def test_nope_is_identity(q_tensor: Tensor) -> None:
    """NoPE: output equals input (no rotation)."""
    axis = NoPEPosition(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    out = axis.encode(q_tensor)
    assert torch.equal(out, q_tensor)


@pytest.mark.unit
def test_offset_shifts_rope(q_tensor: Tensor) -> None:
    """RoPE with offset > 0 should differ from offset = 0."""
    axis = RoPEPosition(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    out_0 = axis.encode(q_tensor, offset=0)
    out_5 = axis.encode(q_tensor, offset=5)
    assert not torch.allclose(out_0, out_5)


@pytest.mark.unit
def test_rope_cos_sin_cache_is_value_identical_and_reused() -> None:
    """RoPE caches the cos/sin table: identical values, second call reuses it.

    The cache is a pure recompute-skip; it must return byte-identical
    tensors and must not grow a new entry for a repeated key.
    """
    axis = RoPEPosition(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    cos_a, sin_a = axis._cos_sin(HEAD_DIM, SEQ_LEN, 0, torch.float32, torch.device("cpu"))
    cos_b, sin_b = axis._cos_sin(HEAD_DIM, SEQ_LEN, 0, torch.float32, torch.device("cpu"))
    # Same key -> same cached objects (reused, not recomputed) and equal values.
    assert cos_a is cos_b and sin_a is sin_b
    assert torch.equal(cos_a, cos_b) and torch.equal(sin_a, sin_b)
    assert len(axis._cos_sin_cache) == 1
    # A different offset is a distinct key -> a new entry, distinct values.
    cos_c, _ = axis._cos_sin(HEAD_DIM, SEQ_LEN, 5, torch.float32, torch.device("cpu"))
    assert len(axis._cos_sin_cache) == 2
    assert not torch.equal(cos_a, cos_c)


@pytest.mark.unit
def test_rope_cache_matches_uncached_encode(q_tensor: Tensor) -> None:
    """Caching does not change encode output (value-identical to recompute)."""
    cached_axis = RoPEPosition(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    out_first = cached_axis.encode(q_tensor, offset=3)
    out_second = cached_axis.encode(q_tensor, offset=3)  # hits the cache
    assert torch.equal(out_first, out_second)


@pytest.mark.unit
def test_isinstance_position_encoding_abc(q_tensor: Tensor) -> None:
    """Every impl satisfies the Layer 0 ABC."""
    from evolutionai.core.interfaces.axes import PositionEncoding

    for cls in (RoPEPosition, NoPEPosition, KerplePosition, LatentPosition):
        assert issubclass(cls, PositionEncoding)


@pytest.mark.unit
def test_axis_re_export_present() -> None:
    """The model.axes.position.base module re-exports PositionAxis = PositionEncoding."""
    from evolutionai.core.interfaces.axes import PositionEncoding as E
    from evolutionai.model.axes.position import PositionAxis as P

    assert P is E
