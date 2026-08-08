"""W1 correctness gates for the real subtractive differential attention.

Locks: the SDPA realization equals an explicit (non-SDPA) reference of the
map ``(softmax(q1 k1^T) - lambda softmax(q2 k2^T)) V`` at the paper scale;
strict causality (no future-token leakage); shape/finite contracts.

The noise-cancellation retrieval proof and the short-train stability proof
are experiment-level (they gate whether differential enters the frozen
base -- see docs/plans/2026-07-05-new-base-redesign-plan.md W1) and live
under experiments/, not here.
"""

from __future__ import annotations

import math

import pytest
import torch

from evolutionai.model.axes.attention.differential import DifferentialAttention
from evolutionai.model.primitives import rms_normalize


def _explicit_reference(axis: DifferentialAttention, q, k, v):
    """The subtractive map computed WITHOUT SDPA (the ground truth)."""
    q1, q2 = axis._pair_split(q)
    k1, k2 = axis._pair_split(k)
    scale = axis._half_scale
    s = q.shape[-2]
    causal = torch.triu(torch.full((s, s), float("-inf")), diagonal=1)

    def amap(qh, kh):
        scores = (qh @ kh.transpose(-1, -2)) * scale + causal
        return torch.softmax(scores, dim=-1)

    a1, a2 = amap(q1, k1), amap(q2, k2)
    lam = axis._lambda()
    ref = (a1 - lam * a2) @ v
    ref = rms_normalize(ref, axis.head_norm, axis.norm_eps)
    return ref * (1.0 - axis.lambda_init)


@pytest.mark.unit
def test_sdpa_realization_matches_explicit_subtractive_map() -> None:
    torch.manual_seed(0)
    axis = DifferentialAttention(dim=448, n_heads=7, head_dim=64, lambda_init=0.8)
    # Randomize the lambda re-parametrization so lambda != lambda_init and
    # the _lambda() path is exercised, not just the init value.
    for p in (axis.lambda_q1, axis.lambda_k1, axis.lambda_q2, axis.lambda_k2):
        p.data.normal_(0, 0.2)
    axis.head_norm.data.normal_(1.0, 0.05)
    q = torch.randn(2, 7, 16, 64)
    k = torch.randn(2, 7, 16, 64)
    v = torch.randn(2, 7, 16, 64)
    got = axis._attend(q, k, v, is_causal=True)
    ref = _explicit_reference(axis, q, k, v)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4), (got - ref).abs().max()


@pytest.mark.unit
def test_independent_paper_reference() -> None:
    # INDEPENDENT reference: recompute the scale (1/sqrt(group_dim)), the
    # scalar lambda (paper formula), and the pair-split from scratch WITHOUT
    # calling axis._half_scale / axis._lambda / axis._pair_split, so a bug in
    # any of those cannot hide by being shared with the reference. Confirms
    # the disputed parts (scale + lambda shape) against the paper directly.
    torch.manual_seed(5)
    head_dim = 64
    axis = DifferentialAttention(dim=256, n_heads=4, head_dim=head_dim, lambda_init=0.8)
    for p in (axis.lambda_q1, axis.lambda_k1, axis.lambda_q2, axis.lambda_k2):
        p.data.normal_(0, 0.2)
    axis.head_norm.data.normal_(1.0, 0.05)
    q = torch.randn(2, 4, 16, head_dim)
    k = torch.randn(2, 4, 16, head_dim)
    v = torch.randn(2, 4, 16, head_dim)

    half, quarter = head_dim // 2, head_dim // 4
    scale = 1.0 / math.sqrt(half)  # paper: 1/sqrt(per-group head dim)
    # scalar lambda, shared across heads (paper), from raw params only
    lam = (
        torch.exp(torch.dot(axis.lambda_q1.detach(), axis.lambda_k1.detach()))
        - torch.exp(torch.dot(axis.lambda_q2.detach(), axis.lambda_k2.detach()))
        + 0.8
    )

    def psplit(t):
        return (
            torch.cat([t[..., :quarter], t[..., half : half + quarter]], dim=-1),
            torch.cat([t[..., quarter:half], t[..., half + quarter :]], dim=-1),
        )

    q1, q2 = psplit(q)
    k1, k2 = psplit(k)
    s = q.shape[-2]
    causal = torch.triu(torch.full((s, s), float("-inf")), diagonal=1)

    def amap(qh, kh):
        return torch.softmax((qh @ kh.transpose(-1, -2)) * scale + causal, dim=-1)

    ref = (amap(q1, k1) - lam * amap(q2, k2)) @ v
    ref = rms_normalize(ref, axis.head_norm, axis.norm_eps) * (1.0 - 0.8)

    got = axis._attend(q, k, v, is_causal=True)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4), (got - ref).abs().max()


@pytest.mark.unit
def test_lambda_is_scalar_shared_across_heads() -> None:
    # Paper: lambda is ONE scalar per layer, shared across heads (per-head
    # flexibility is in the output norm, not lambda). Lock the shape so a
    # future edit to per-head lambda is a deliberate, visible change.
    axis = DifferentialAttention(dim=448, n_heads=7, head_dim=64)
    assert axis._lambda().shape == torch.Size([])  # scalar
    assert axis.lambda_q1.shape == torch.Size([32])  # R^{head_dim/2}


@pytest.mark.unit
def test_scale_is_half_head_dim_not_full() -> None:
    # The paper scale is 1/sqrt(d_half); a silent 1/sqrt(head_dim) would be
    # the bug the plan's SCALE CAUTION warns about.
    axis = DifferentialAttention(dim=128, n_heads=2, head_dim=64)
    assert math.isclose(axis._half_scale, 1.0 / math.sqrt(32))
    assert not math.isclose(axis._half_scale, 1.0 / math.sqrt(64))


@pytest.mark.unit
def test_causal_no_future_leak() -> None:
    torch.manual_seed(1)
    axis = DifferentialAttention(dim=128, n_heads=2, head_dim=64, lambda_init=0.8)
    q = torch.randn(1, 2, 12, 64)
    k = torch.randn(1, 2, 12, 64)
    v = torch.randn(1, 2, 12, 64)
    out_a = axis._attend(q, k, v, is_causal=True)
    # Perturb the LAST timestep's key/value; outputs at earlier positions
    # must not move (no future -> past leakage).
    k2, v2 = k.clone(), v.clone()
    k2[:, :, -1, :].normal_()
    v2[:, :, -1, :].normal_()
    out_b = axis._attend(q, k2, v2, is_causal=True)
    assert torch.allclose(out_a[:, :, :-1], out_b[:, :, :-1], atol=1e-6)


@pytest.mark.unit
def test_lambda_zero_at_zero_params_and_zero_init() -> None:
    # With zero lambda vectors AND lambda_init=0, lambda == 0 exactly
    # (exp(0) - exp(0) + 0), i.e. differential collapses to a single map --
    # the neutral state the growth catalog relied on.
    axis = DifferentialAttention(dim=128, n_heads=2, head_dim=64, lambda_init=0.0)
    assert torch.allclose(axis._lambda(), torch.zeros(()))


@pytest.mark.unit
def test_odd_head_dim_rejected() -> None:
    with pytest.raises(ValueError):
        DifferentialAttention(dim=63, n_heads=1, head_dim=63)


@pytest.mark.unit
def test_forward_shape_and_finite() -> None:
    torch.manual_seed(2)
    axis = DifferentialAttention(dim=448, n_heads=7, head_dim=64, qk_norm=True)
    x = torch.randn(2, 16, 448)
    pos = torch.zeros(2, 7, 16, 64)  # no-op position placeholder
    out = axis.forward(x, pos)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


@pytest.mark.unit
def test_forward_with_real_rope_is_active_and_finite() -> None:
    # The base layout runs differential + REAL rope (L4/L8/L12). rotate_half
    # RoPE is applied to the FULL head_dim upstream; the pair-preserving
    # split must keep it a valid position-aware map. Assert: finite, shape,
    # and that rope actually changes the output (not a silent no-op).
    from evolutionai.model.axes.position.rope import RoPEPosition

    torch.manual_seed(3)
    axis = DifferentialAttention(dim=448, n_heads=7, head_dim=64, qk_norm=True)
    rope = RoPEPosition(dim=448, n_heads=7, head_dim=64)
    x = torch.randn(2, 16, 448)
    out_rope = axis.forward(x, rope)
    out_norope = axis.forward(x, object())  # no .encode -> position no-op
    assert out_rope.shape == x.shape
    assert torch.isfinite(out_rope).all()
    # rope must have a real effect on the differential output.
    assert not torch.allclose(out_rope, out_norope, atol=1e-4)


@pytest.mark.unit
def test_rope_encoded_inputs_still_match_explicit_map() -> None:
    # Feed the SAME rope-encoded q/k to both _attend and the explicit
    # reference: the SDPA realization must equal the explicit subtractive
    # map on rope-encoded inputs too (not just raw random ones).
    from evolutionai.model.axes.position.rope import RoPEPosition

    torch.manual_seed(4)
    axis = DifferentialAttention(dim=256, n_heads=4, head_dim=64, lambda_init=0.8)
    for p in (axis.lambda_q1, axis.lambda_k1, axis.lambda_q2, axis.lambda_k2):
        p.data.normal_(0, 0.2)
    rope = RoPEPosition(dim=256, n_heads=4, head_dim=64)
    q = rope.encode(torch.randn(2, 4, 16, 64))
    k = rope.encode(torch.randn(2, 4, 16, 64))
    v = torch.randn(2, 4, 16, 64)
    got = axis._attend(q, k, v, is_causal=True)
    ref = _explicit_reference(axis, q, k, v)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4), (got - ref).abs().max()
