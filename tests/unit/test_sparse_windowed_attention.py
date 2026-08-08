"""Windowed sparse attention tests (base plan F0-1).

Locks the archive local-recall design: query ``q`` attends key ``k`` iff
``k <= q`` AND (``q - k < window`` OR ``k % anchor_period == 0``). The old
top-k score filter had no locality and no anchor structure; these tests
make a silent regression to score-based selection impossible.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from evolutionai.config.growth import genesis_hybrid_block_specs
from evolutionai.core.types.kuark import KuarkConfig
from evolutionai.model.axes.attention.sparse import (
    ANCHOR_PERIOD,
    WINDOW,
    SparseAttention,
    allowed_keys,
)
from evolutionai.model.builder import ModelBuilder
from evolutionai.model.record import capture, rebuild
from evolutionai.model.registry import AxisRegistry

DIM = 64
N_HEADS = 4
HEAD_DIM = 16


@pytest.mark.unit
def test_allowed_keys_exact_set() -> None:
    """The mask matches the definition position-by-position (small exhaustive case)."""
    seq, window, anchor = 12, 4, 3
    mask = allowed_keys(seq, window, anchor)
    assert mask.shape == (seq, seq) and mask.dtype == torch.bool
    for qi in range(seq):
        for ki in range(seq):
            expect = ki <= qi and ((qi - ki < window) or (ki % anchor == 0))
            assert mask[qi, ki].item() == expect, (qi, ki)


@pytest.mark.unit
def test_allowed_keys_window_edge_and_anchor_columns() -> None:
    """q - k == window is OUT, q - k == window - 1 is IN; anchor columns stay visible."""
    seq, window, anchor = 32, 8, 5
    mask = allowed_keys(seq, window, anchor)
    q = 20
    assert not mask[q, q - window].item() or (q - window) % anchor == 0
    # Pick a non-anchor key exactly at the window edge to isolate the window rule.
    k_edge = q - window
    if k_edge % anchor == 0:
        q, k_edge = 21, 21 - window
    assert k_edge % anchor != 0
    assert not mask[q, k_edge].item()
    assert mask[q, q - window + 1].item()
    # Every anchor column is visible to ALL later queries, however distant.
    for k in range(0, seq, anchor):
        assert mask[seq - 1, k].item()


@pytest.mark.unit
def test_allowed_keys_degenerates_to_full_causal_for_short_seq() -> None:
    """For seq <= window the mask is exactly the causal lower triangle."""
    for seq in (1, 4, WINDOW):
        mask = allowed_keys(seq, WINDOW, ANCHOR_PERIOD)
        tril = torch.ones(seq, seq, dtype=torch.bool).tril()
        assert torch.equal(mask, tril)


@pytest.mark.unit
def test_allowed_keys_never_allows_future() -> None:
    """Causality holds for every (window, anchor) combination tried."""
    for window, anchor in ((1, 1), (4, 3), (128, 16), (7, 16)):
        mask = allowed_keys(50, window, anchor)
        assert not mask.triu(1).any()


@pytest.mark.unit
def test_attend_matches_dense_reference_on_allowed_set() -> None:
    """Module output equals a per-query softmax over exactly the allowed keys."""
    torch.manual_seed(0)
    seq, window, anchor = 24, 6, 4
    attn = SparseAttention(
        dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM, window=window, anchor_period=anchor
    )
    q = torch.randn(2, N_HEADS, seq, HEAD_DIM)
    k = torch.randn(2, N_HEADS, seq, HEAD_DIM)
    v = torch.randn(2, N_HEADS, seq, HEAD_DIM)
    out = attn._attend(q, k, v)
    mask = allowed_keys(seq, window, anchor)
    ref = torch.zeros_like(out)
    for qi in range(seq):
        keys = mask[qi].nonzero(as_tuple=True)[0]
        scores = torch.einsum("bhd,bhkd->bhk", q[:, :, qi], k[:, :, keys]) * attn.scale
        w = F.softmax(scores, dim=-1)
        ref[:, :, qi] = torch.einsum("bhk,bhkd->bhd", w, v[:, :, keys])
    assert torch.allclose(out, ref, atol=1e-5)


@pytest.mark.unit
def test_allowed_keys_cache_returns_same_object_for_same_args() -> None:
    """A repeat call with identical args is a cache hit: SAME tensor, equal values."""
    seq, window, anchor = 20, 6, 4
    first = allowed_keys(seq, window, anchor)
    second = allowed_keys(seq, window, anchor)
    assert second is first
    assert torch.equal(first, second)


@pytest.mark.unit
def test_allowed_keys_cache_distinguishes_args() -> None:
    """Different args produce different mask objects with different contents."""
    base = allowed_keys(20, 6, 4)
    assert allowed_keys(21, 6, 4) is not base
    assert allowed_keys(20, 7, 4) is not base
    assert allowed_keys(20, 6, 5) is not base
    other = allowed_keys(20, 7, 4)
    assert not torch.equal(base, other)


@pytest.mark.unit
def test_forward_identical_across_repeated_calls() -> None:
    """Two forwards of one module over the same input match bit-for-bit (cache safe)."""
    torch.manual_seed(0)
    seq, window, anchor = 24, 6, 4
    attn = SparseAttention(
        dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM, window=window, anchor_period=anchor
    )
    q = torch.randn(2, N_HEADS, seq, HEAD_DIM)
    k = torch.randn(2, N_HEADS, seq, HEAD_DIM)
    v = torch.randn(2, N_HEADS, seq, HEAD_DIM)
    out_first = attn._attend(q, k, v)
    out_second = attn._attend(q, k, v)
    assert torch.equal(out_first, out_second)


@pytest.mark.unit
def test_forward_identical_across_repeated_calls_cuda() -> None:
    """GPU leg: repeated forward is identical and the cache keys device separately."""
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory on this machine")
    device = torch.device("cuda")
    torch.manual_seed(0)
    seq, window, anchor = 24, 6, 4
    attn = SparseAttention(
        dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM, window=window, anchor_period=anchor
    ).to(device)
    q = torch.randn(2, N_HEADS, seq, HEAD_DIM, device=device)
    k = torch.randn(2, N_HEADS, seq, HEAD_DIM, device=device)
    v = torch.randn(2, N_HEADS, seq, HEAD_DIM, device=device)
    out_first = attn._attend(q, k, v)
    out_second = attn._attend(q, k, v)
    assert torch.equal(out_first, out_second)
    cuda_mask = allowed_keys(seq, window, anchor, device=device)
    cpu_mask = allowed_keys(seq, window, anchor)
    assert cuda_mask.device.type == "cuda"
    assert cuda_mask is not cpu_mask
    assert torch.equal(cuda_mask.cpu(), cpu_mask)


@pytest.mark.unit
def test_defaults_are_the_spec_constants() -> None:
    """The base-run spec values (128 / 16) are the class defaults, not knobs."""
    attn = SparseAttention(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    assert attn.window == 128 and attn.anchor_period == 16
    with pytest.raises(ValueError):
        SparseAttention(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM, window=0)


def _hybrid_cfg() -> KuarkConfig:
    return KuarkConfig(
        n_layers=6,
        dim=128,
        n_heads=2,
        head_dim=64,
        vocab_size=256,
        max_seq_len=512,
        qk_norm=True,
    )


@pytest.mark.unit
def test_record_round_trip_with_windowed_sparse() -> None:
    """capture -> rebuild -> strict load stays intact with the windowed axis."""
    specs = genesis_hybrid_block_specs(6)
    net = ModelBuilder().build(_hybrid_cfg(), block_specs=specs)
    rec = capture(net)
    clone = rebuild(rec, AxisRegistry.default())
    clone.load_state_dict(net.state_dict())


@pytest.mark.unit
def test_hybrid_base_gpu_forward_backward_finite() -> None:
    """GPU real-flow: hybrid base with seq > window runs fwd/bwd with finite grads."""
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for real-flow hybrid base check")
    device = torch.device("cuda")
    specs = genesis_hybrid_block_specs(6)
    net = ModelBuilder().build(_hybrid_cfg(), block_specs=specs).to(device)
    # seq 256 > window 128 so the sliding-window + anchor path is exercised.
    tokens = torch.randint(0, 256, (2, 256), device=device)
    logits = net(tokens)
    assert torch.isfinite(logits).all()
    loss = logits.float().pow(2).mean()
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.unit
def test_sdpa_path_matches_dense_reference() -> None:
    """The fused SDPA path must reproduce the dense masked-softmax math.

    Reference = the pre-SDPA implementation (matmul -> masked_fill(-inf)
    -> softmax -> matmul), written out in the test body. fp32 on CPU is compared
    tightly; the CUDA leg (mandatory GPU verification) compares the same
    fp32 math on device.
    """
    from evolutionai.model.axes.attention.sparse import SparseAttention, allowed_keys

    def _dense_reference(attn: SparseAttention, q, k, v):
        scores = torch.matmul(q, k.transpose(-2, -1)) * attn.scale
        allowed = allowed_keys(
            scores.size(-1), attn.window, attn.anchor_period, device=scores.device
        )
        scores = scores.masked_fill(~allowed, float("-inf"))
        return torch.matmul(torch.softmax(scores, dim=-1), v)

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    for device in devices:
        torch.manual_seed(11)
        attn = SparseAttention(dim=32, n_heads=2, head_dim=16, window=8, anchor_period=4)
        attn = attn.to(device)
        q = torch.randn(2, 2, 64, 16, device=device)
        k = torch.randn(2, 2, 64, 16, device=device)
        v = torch.randn(2, 2, 64, 16, device=device)
        got = attn._attend(q, k, v)
        want = _dense_reference(attn, q, k, v)
        assert torch.allclose(got, want, atol=1e-5, rtol=1e-4), (
            f"SDPA sparse path diverged from dense reference on {device}: "
            f"max abs diff {(got - want).abs().max().item()}"
        )
