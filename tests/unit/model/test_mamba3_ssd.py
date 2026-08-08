"""Mamba-3 axis correctness: chunked scans vs sequential references.

Pins the arXiv 2603.15569 recurrence for both pool variants:

  h_t = alpha_t h_{t-1} + beta_t B~_{t-1} x_{t-1} + gamma_t B~_t x_t
  y_t = C~_t^T h_t

with B~/C~ the cumulative data-dependent rotations of B/C. The module
implements this as two shared-decay chunked SSD scans (SISO) or their
rank-R generalisation (MIMO); these tests re-derive the output with an
explicit Python loop from the SAME module parameters and require
element-wise agreement.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from evolutionai.model.axes.attention.mamba3 import (
    Mamba3Attention,
    Mamba3MIMOAttention,
    _rotate_pairs,
)
from evolutionai.model.registry import AxisRegistry

DIM, HEADS, HEAD_DIM, STATE, CHUNK = 48, 3, 16, 8, 8
SEQ = 3 * CHUNK + 5  # exercises both full chunks and the ragged tail pad


def _siso_pre(m: Mamba3Attention, x: torch.Tensor):
    """Re-run the module's pre-scan plumbing (projections, norms, coeffs)."""
    b, s, _ = x.shape
    h, p, n = m.n_heads, m.head_dim, m.d_state
    proj = m.in_proj(x)
    z, xs, bmat, cmat, dt, lam = torch.split(
        proj, [m.inner_dim, m.inner_dim, h * n, h * n, h, h], dim=-1
    )
    xs = F.silu(xs).reshape(b, s, h, p)
    bmat = bmat.reshape(b, s, h, n)
    cmat = cmat.reshape(b, s, h, n)
    bmat = bmat * torch.rsqrt(bmat.pow(2).mean(-1, keepdim=True) + m.norm_eps)
    bmat = bmat * m.b_scale + m.b_bias
    cmat = cmat * torch.rsqrt(cmat.pow(2).mean(-1, keepdim=True) + m.norm_eps)
    cmat = cmat * m.c_scale + m.c_bias
    dt = F.softplus(dt + m.dt_bias)
    lam = torch.sigmoid(lam + m.lam_bias)
    a = -torch.exp(m.A_log)
    d_a = a[None, None, :] * dt
    theta = torch.exp(m.theta_log)
    phi = torch.cumsum(dt.unsqueeze(-1) * theta[None, None, :, :], dim=1)
    cos, sin = torch.cos(phi), torch.sin(phi)
    b_rot = _rotate_pairs(bmat, cos, sin)
    c_rot = _rotate_pairs(cmat, cos, sin)
    return z, xs, b_rot, c_rot, dt, lam, d_a


def test_siso_matches_sequential_reference() -> None:
    torch.manual_seed(0)
    m = Mamba3Attention(DIM, HEADS, HEAD_DIM, qk_norm=False, d_state=STATE, chunk_size=CHUNK)
    m = m.double().eval()
    x = torch.randn(2, SEQ, DIM, dtype=torch.float64)
    with torch.no_grad():
        got = m(x, None)
        z, xs, b_rot, c_rot, dt, lam, d_a = _siso_pre(m, x)
        alpha = torch.exp(d_a)
        gamma = lam * dt
        beta = (1.0 - lam) * dt * alpha
        b2, s = x.shape[0], x.shape[1]
        h, p, n = m.n_heads, m.head_dim, m.d_state
        state = torch.zeros(b2, h, p, n, dtype=torch.float64)
        ys = []
        for t in range(s):
            state = state * alpha[:, t][..., None, None]
            if t > 0:
                inj_prev = torch.einsum("bhp,bhn->bhpn", xs[:, t - 1], b_rot[:, t - 1])
                state = state + beta[:, t][..., None, None] * inj_prev
            inj_cur = torch.einsum("bhp,bhn->bhpn", xs[:, t], b_rot[:, t])
            state = state + gamma[:, t][..., None, None] * inj_cur
            ys.append(torch.einsum("bhpn,bhn->bhp", state, c_rot[:, t]))
        y = torch.stack(ys, dim=1) + xs * m.D[None, None, :, None]
        y = y.reshape(b2, s, m.inner_dim) * F.silu(z)
        want = m.out_proj(y)
    assert torch.allclose(got, want, atol=1e-9, rtol=1e-7), (
        f"SISO chunked scan diverged from the sequential reference; "
        f"max abs err {(got - want).abs().max().item():.3e}"
    )


def test_mimo_matches_sequential_reference() -> None:
    torch.manual_seed(1)
    m = Mamba3MIMOAttention(
        DIM, HEADS, HEAD_DIM, qk_norm=False, d_state=STATE, chunk_size=CHUNK, rank=3
    )
    m = m.double().eval()
    x = torch.randn(2, SEQ, DIM, dtype=torch.float64)
    with torch.no_grad():
        got = m(x, None)
        b2, s = x.shape[0], x.shape[1]
        h, p, n, r = m.n_heads, m.head_dim, m.d_state, m.rank
        proj = m.in_proj(x)
        z, xs, bmat, cmat, dt, lam = torch.split(
            proj, [m.inner_dim, m.inner_dim, h * r * n, h * r * n, h, h], dim=-1
        )
        xs = F.silu(xs).reshape(b2, s, h, p)
        bmat = bmat.reshape(b2, s, h, r, n)
        cmat = cmat.reshape(b2, s, h, r, n)
        bmat = bmat * torch.rsqrt(bmat.pow(2).mean(-1, keepdim=True) + m.norm_eps)
        bmat = bmat * m.b_scale + m.b_bias
        cmat = cmat * torch.rsqrt(cmat.pow(2).mean(-1, keepdim=True) + m.norm_eps)
        cmat = cmat * m.c_scale + m.c_bias
        dt = F.softplus(dt + m.dt_bias)
        lam = torch.sigmoid(lam + m.lam_bias)
        a = -torch.exp(m.A_log)
        d_a = a[None, None, :] * dt
        theta = torch.exp(m.theta_log)
        phi = torch.cumsum(dt.unsqueeze(-1) * theta[None, None, :, :], dim=1)
        cos = torch.cos(phi).unsqueeze(3)
        sin = torch.sin(phi).unsqueeze(3)
        b_rot = _rotate_pairs(bmat, cos, sin)
        c_rot = _rotate_pairs(cmat, cos, sin)
        x_rank = xs.unsqueeze(3) * m.x_rank_scale[None, None, :, :, :]
        alpha = torch.exp(d_a)
        gamma = lam * dt
        beta = (1.0 - lam) * dt * alpha
        state = torch.zeros(b2, h, p, n, dtype=torch.float64)
        ys = []
        for t in range(s):
            state = state * alpha[:, t][..., None, None]
            if t > 0:
                inj_prev = torch.einsum("bhrp,bhrn->bhpn", x_rank[:, t - 1], b_rot[:, t - 1])
                state = state + beta[:, t][..., None, None] * inj_prev
            inj_cur = torch.einsum("bhrp,bhrn->bhpn", x_rank[:, t], b_rot[:, t])
            state = state + gamma[:, t][..., None, None] * inj_cur
            ys.append(torch.einsum("bhpn,bhrn->bhrp", state, c_rot[:, t]))
        y_rank = torch.stack(ys, dim=1)  # (b, s, h, r, p)
        y = (y_rank * m.y_rank_combine[None, None, :, :, :]).sum(dim=3)
        y = y + xs * m.D[None, None, :, None]
        y = y.reshape(b2, s, m.inner_dim) * F.silu(z)
        want = m.out_proj(y)
    assert torch.allclose(got, want, atol=1e-9, rtol=1e-7), (
        f"MIMO chunked scan diverged from the sequential reference; "
        f"max abs err {(got - want).abs().max().item():.3e}"
    )


def test_euler_reduction_recovers_single_scan() -> None:
    """lam -> 1 and theta -> 0 collapse the trapezoidal rotary recurrence to
    Mamba-2's Euler update: the module must equal ONE plain SSD scan."""
    from evolutionai.model.axes.attention.mamba2 import _ssd_chunked

    torch.manual_seed(2)
    m = Mamba3Attention(DIM, HEADS, HEAD_DIM, qk_norm=False, d_state=STATE, chunk_size=CHUNK)
    with torch.no_grad():
        m.lam_bias.fill_(30.0)  # sigmoid -> 1 (Euler endpoint only)
        m.theta_log.fill_(-40.0)  # exp -> ~0 (no rotation)
    m = m.double().eval()
    x = torch.randn(2, SEQ, DIM, dtype=torch.float64)
    with torch.no_grad():
        got = m(x, None)
        z, xs, b_rot, c_rot, dt, lam, d_a = _siso_pre(m, x)
        x_in = xs * dt.unsqueeze(-1)
        pad = (CHUNK - SEQ % CHUNK) % CHUNK
        x_pad = F.pad(x_in, (0, 0, 0, 0, 0, pad))
        a_pad = F.pad(d_a, (0, 0, 0, pad))
        b_pad = F.pad(b_rot, (0, 0, 0, 0, 0, pad))
        c_pad = F.pad(c_rot, (0, 0, 0, 0, 0, pad))
        y = _ssd_chunked(x_pad, a_pad, b_pad, c_pad, CHUNK)[:, :SEQ]
        y = y + xs * m.D[None, None, :, None]
        y = y.reshape(2, SEQ, m.inner_dim) * F.silu(z)
        want = m.out_proj(y)
    assert torch.allclose(got, want, atol=1e-9, rtol=1e-7)


@pytest.mark.parametrize("cls", [Mamba3Attention, Mamba3MIMOAttention])
def test_causal(cls) -> None:
    """Perturbing token t must not change any output before t."""
    torch.manual_seed(3)
    m = cls(DIM, HEADS, HEAD_DIM, qk_norm=True, d_state=STATE, chunk_size=CHUNK)
    m = m.double().eval()
    x = torch.randn(1, SEQ, DIM, dtype=torch.float64)
    t0 = SEQ // 2
    x2 = x.clone()
    x2[0, t0] += 10.0
    with torch.no_grad():
        y1 = m(x, None)
        y2 = m(x2, None)
    assert torch.allclose(y1[:, :t0], y2[:, :t0], atol=1e-9), (
        "future-token perturbation leaked into past outputs (causality broken)"
    )
    assert not torch.allclose(y1[:, t0:], y2[:, t0:]), (
        "perturbation had no effect at/after its own position"
    )


def test_head_split_interface_and_registry_cuda() -> None:
    """Both kinds build from the default registry and run on CUDA with the
    4-D head-split interface (project rule: GPU tests run on the GPU)."""
    assert torch.cuda.is_available(), "CUDA required (project GPU-test mandate)"
    reg = AxisRegistry.default()
    for kind in ("mamba3", "mamba3_mimo"):
        m = reg.build_attention(
            kind, dim=DIM, n_heads=HEADS, head_dim=HEAD_DIM, qk_norm=True
        ).cuda()
        assert m.is_fast_path
        x4 = torch.randn(2, HEADS, SEQ, HEAD_DIM, device="cuda")
        y4 = m(x4, None)
        assert y4.shape == x4.shape
        x3 = torch.randn(2, SEQ, DIM, device="cuda")
        y3 = m(x3, None)
        assert y3.shape == x3.shape
        assert torch.isfinite(y3).all() and torch.isfinite(y4).all()


def test_fused_path_matches_fallback() -> None:
    """When the mamba-ssm kernel is present, the fused two-call path must
    agree with the pure-PyTorch fallback within kernel numerics."""
    from evolutionai.model.axes.attention import mamba3 as m3
    from evolutionai.model.axes.attention.mamba2 import fused_ssd_available

    if not fused_ssd_available():
        pytest.skip("mamba-ssm fused kernel not importable in this env")
    assert torch.cuda.is_available(), "CUDA required (project GPU-test mandate)"
    torch.manual_seed(4)
    m = Mamba3Attention(DIM, HEADS, HEAD_DIM, qk_norm=True, d_state=STATE, chunk_size=CHUNK)
    m = m.cuda().float().eval()
    x = torch.randn(2, SEQ, DIM, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        y_fused = m(x, None)
        orig = m3.fused_ssd_available
        m3.fused_ssd_available = lambda: False  # force the fallback branch
        try:
            y_ref = m(x, None)
        finally:
            m3.fused_ssd_available = orig
    assert torch.allclose(y_fused, y_ref, atol=2e-3, rtol=2e-3), (
        f"fused mamba3 path diverged from the pure fallback; "
        f"max abs err {(y_fused - y_ref).abs().max().item():.3e}"
    )
