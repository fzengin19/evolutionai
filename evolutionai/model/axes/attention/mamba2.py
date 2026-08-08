"""Mamba-2 / SSD selective state-space axis (Dao & Gu 2024, arXiv 2405.21060).

Mamba-2 replaces Mamba-1's sequential selective scan with the **state-space
duality (SSD)** algorithm: a scalar-per-head state transition ``A`` turns the
recurrence into a chunked matrix-multiply, which maps onto tensor cores and
runs an order of magnitude faster than the Mamba-1 Python loop while staying
mathematically equivalent to the sequential reference.

Two forward paths, selected automatically and numerically identical up to
fp tolerance:

* **Fused fast path** -- when ``mamba-ssm`` (Triton ``mamba_chunk_scan_combined``)
  is importable and the input is on CUDA. Built from source for this project's
  Blackwell / SM_120 GPU; kept OPTIONAL and lazily imported so the axis (and
  the whole ``evolutionai`` package) runs on a plain PyTorch install with no
  external kernel dependency -- exactly the liger-kernel ``perf`` extra
  convention (see ``pyproject.toml``).
* **Pure-PyTorch SSD fallback** -- the chunked-matmul scan (``_ssd_chunked``),
  used on CPU, when the fused kernel is absent, or in tests. Verified against
  the sequential reference in ``tests/unit/model/test_mamba2_ssd.py``.

Stability / correctness invariants (mirror the Mamba-1 axis, plan §5.0 #8):

* ``A = -exp(A_log)`` is strictly negative, so the per-step decay
  ``exp(dt * A)`` lives in ``(0, 1)`` for any positive ``dt`` -- the
  recurrence decays, never grows.
* ``dt = softplus(dt_raw + dt_bias)`` is strictly positive.
* The input contribution is the **canonical** ``dt * B * x`` (Euler/ZOH
  discretisation ``B_bar = dt * B``). The archive benchmark left the ``dt``
  factor off the input; it is restored here so the fallback matches the fused
  kernel exactly.
* The depthwise conv is CAUSAL: left-pad by ``d_conv - 1`` and slice
  ``[..., :s]`` so position ``t`` never reads ``t+1`` (no next-token label
  leak -- the same guard the Mamba-1 axis documents).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from evolutionai.core.interfaces.axes import AttentionAxis

__all__ = ["Mamba2Attention", "fused_ssd_available"]


# ---------------------------------------------------------------------------
# Optional fused kernel (built from source into the dedicated venv for the
# Blackwell GPU). Import is lazy + guarded so import of this module never
# fails on a plain PyTorch install.
# ---------------------------------------------------------------------------
try:  # pragma: no cover - availability depends on the runtime environment
    from mamba_ssm.ops.triton.ssd_combined import (
        mamba_chunk_scan_combined as _mamba_chunk_scan_combined,
    )

    _HAS_MAMBA_SSM = True
except Exception:  # noqa: BLE001 - any import failure means no fast path
    _mamba_chunk_scan_combined = None
    _HAS_MAMBA_SSM = False


def fused_ssd_available() -> bool:
    """Whether the fused ``mamba_ssm`` SSD kernel imported successfully.

    Public preflight surface: the long-run launcher refuses to start a
    mamba2-bearing base run on the pure-PyTorch fallback (an order of
    magnitude slower), and the import guard above is module-private.
    NOTE: a ``True`` here still requires CUDA inputs at call time — the
    per-forward selection is ``fused available AND x.is_cuda``. Do not
    confuse with ``Mamba2Attention.is_fast_path()``, which reports the
    axis contract, not kernel selection.
    """
    return _HAS_MAMBA_SSM


def _segsum(x: Tensor) -> Tensor:
    """Segment-sum: ``x`` of shape ``(..., T)`` -> ``(..., T, T)``.

    Lower-triangular cumulative-sum matrix of the per-step log-decays;
    ``exp(_segsum(dA))`` is the intra-chunk decay matrix ``L[i, j] =
    prod_{j < t <= i} exp(dA_t)`` (0 above the diagonal).
    """
    t = x.shape[-1]
    x = x.unsqueeze(-1).expand(*x.shape, t)
    lower = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), -1)
    x = x.masked_fill(~lower, 0)
    x_cumsum = torch.cumsum(x, dim=-2)
    diag = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), 0)
    return x_cumsum.masked_fill(~diag, float("-inf"))


def _ssd_chunked(x: Tensor, a: Tensor, b: Tensor, c: Tensor, block_len: int) -> Tensor:
    """Chunked-matmul SSD scan (pure PyTorch reference / fallback).

    Args:
        x: ``(batch, len, heads, head_dim)`` -- already scaled by ``dt``.
        a: ``(batch, len, heads)`` -- per-step log-decay ``dt * A``.
        b, c: ``(batch, len, heads, state)`` -- SSM input/output maps.
        block_len: chunk size; ``len`` must be a multiple of it.

    Returns:
        ``(batch, len, heads, head_dim)``.
    """
    bsz, length, heads, head_dim = x.shape
    state = b.shape[-1]
    n_chunks = length // block_len
    xc = x.reshape(bsz, n_chunks, block_len, heads, head_dim)
    ac = a.reshape(bsz, n_chunks, block_len, heads).permute(0, 3, 1, 2)  # (b,h,c,L)
    bc = b.reshape(bsz, n_chunks, block_len, heads, state)
    cc = c.reshape(bsz, n_chunks, block_len, heads, state)
    a_cumsum = torch.cumsum(ac, dim=-1)  # (b,h,c,L)
    # 1) intra-chunk (block-diagonal) output
    decay_l = torch.exp(_segsum(ac))  # (b,h,c,L,L)
    y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", cc, bc, decay_l, xc)
    # 2) each chunk's end state
    decay_states = torch.exp(a_cumsum[..., -1:] - a_cumsum)  # (b,h,c,L)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", bc, decay_states, xc)
    # 3) inter-chunk recurrence over chunk-end states
    init = torch.zeros_like(states[:, :1])
    states = torch.cat([init, states], dim=1)  # (b,c+1,h,p,n)
    decay_chunk = torch.exp(_segsum(F.pad(a_cumsum[..., -1], (1, 0))))  # (b,h,c+1,c+1)
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states = new_states[:, :-1]  # (b,c,h,p,n)
    # 4) state contribution to each chunk's output
    state_decay_out = torch.exp(a_cumsum)  # (b,h,c,L)
    y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", cc, states, state_decay_out)
    return (y_diag + y_off).reshape(bsz, length, heads, head_dim)


class Mamba2Attention(AttentionAxis):
    """Mamba-2 SSD block: 5-way in-proj -> causal conv+SiLU -> SSD scan -> gate.

    Interface matches every attention axis: ``__init__(dim, n_heads,
    head_dim, *, qk_norm=...)`` and ``forward(x, position)`` accepting a
    3-D ``(b, s, dim)`` or a head-split 4-D ``(b, heads, s, head_dim)``
    tensor and returning the same rank. ``position`` is ignored -- an SSM
    carries position implicitly, so mamba layers pair with NoPE.

    The head geometry follows the axis contract: the SSD "inner" width is
    ``n_heads * head_dim`` (== ``dim`` in the balanced base). ``d_state``
    and ``chunk_size`` are internal SSD knobs.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        *,
        qk_norm: bool = False,
        norm_eps: float = 1e-6,
        d_state: int = 64,
        chunk_size: int = 32,
        d_conv: int = 4,
    ) -> None:
        nn.Module.__init__(self)
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.n_heads * self.head_dim
        self.d_state = int(d_state)
        self.chunk_size = int(chunk_size)
        self.d_conv = int(d_conv)
        self.qk_norm = bool(qk_norm)
        self.norm_eps = float(norm_eps)

        # in_proj -> z (inner) | x (inner) | B (h*n) | C (h*n) | dt (h)
        self.in_proj = nn.Linear(
            self.dim,
            2 * self.inner_dim + 2 * self.n_heads * self.d_state + self.n_heads,
            bias=False,
        )
        # CAUSAL depthwise conv over the x||B||C stream: left-pad d_conv-1,
        # slice ``[..., :s]`` in forward so out[t] reads only inputs <= t.
        self._conv_dim = self.inner_dim + 2 * self.n_heads * self.d_state
        self.conv1d = nn.Conv1d(
            self._conv_dim, self._conv_dim, kernel_size=self.d_conv,
            padding=self.d_conv - 1, groups=self._conv_dim,
        )
        # Scalar-per-head state transition (the SSD constraint that enables
        # the chunked matmul). Canonical Mamba-2 init (official code):
        #   A = -exp(A_log), A_log ~ log(Uniform(1, 16))  -> A in [-16, -1]
        # A_log stored so A stays strictly < 0 as it drifts in training.
        self.A_log = nn.Parameter(torch.log(torch.empty(self.n_heads).uniform_(1.0, 16.0)))
        self.D = nn.Parameter(torch.ones(self.n_heads))
        # dt_bias inverse-softplus'd so softplus(dt_bias) ~ Uniform-in-log
        # [dt_min, dt_max] = [1e-3, 1e-1] at init (canonical Mamba-2 step size).
        dt_min, dt_max = 1e-3, 1e-1
        dt = torch.exp(
            torch.empty(self.n_heads).uniform_(0.0, 1.0)
            * (torch.log(torch.tensor(dt_max)) - torch.log(torch.tensor(dt_min)))
            + torch.log(torch.tensor(dt_min))
        ).clamp_min(1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inv_softplus(dt)
        self.out_proj = nn.Linear(self.inner_dim, self.dim, bias=False)
        if self.qk_norm:
            self.x_norm = nn.Parameter(torch.ones(self.head_dim))
            self.z_norm = nn.Parameter(torch.ones(self.inner_dim))

    @property
    def is_fast_path(self) -> bool:
        # SSD is a vectorised matmul scan (no Python loop over the sequence),
        # so it is a fast path whether or not the fused kernel is present.
        return True

    def forward(self, x: Tensor, position: object) -> Tensor:
        if x.dim() == 4 and x.shape[1] == self.n_heads and x.shape[-1] == self.head_dim:
            b, h, s, d_h = x.shape
            x3 = x.permute(0, 2, 1, 3).contiguous().view(b, s, h * d_h)
            out3 = self._run_forward_3d(x3)
            return out3.view(b, s, h, d_h).permute(0, 2, 1, 3).contiguous()
        return self._run_forward_3d(x)

    def _run_forward_3d(self, x: Tensor) -> Tensor:
        b, s, _ = x.shape
        h, p, n = self.n_heads, self.head_dim, self.d_state
        proj = self.in_proj(x)
        z, xbc, dt = torch.split(
            proj, [self.inner_dim, self._conv_dim, self.n_heads], dim=-1
        )
        # causal depthwise conv + SiLU on the x||B||C stream
        xbc = self.conv1d(xbc.transpose(1, 2))[..., :s].transpose(1, 2)
        xbc = F.silu(xbc)
        xs, bmat, cmat = torch.split(
            xbc, [self.inner_dim, h * n, h * n], dim=-1
        )
        xs = xs.reshape(b, s, h, p)
        bmat = bmat.reshape(b, s, h, n)
        cmat = cmat.reshape(b, s, h, n)
        if self.qk_norm:
            xs = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + self.norm_eps)
            xs = xs * self.x_norm
            z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + self.norm_eps)
            z = z * self.z_norm
        dt = F.softplus(dt + self.dt_bias)  # (b, s, h), strictly positive
        a = -torch.exp(self.A_log)  # (h,), strictly negative

        if _HAS_MAMBA_SSM and x.is_cuda:
            # Fused Triton path: kernel applies dt to the input and the D
            # skip internally (dt_softplus=False -- dt already positive).
            y = _mamba_chunk_scan_combined(
                xs, dt, a, bmat, cmat, self.chunk_size, D=self.D,
                z=None, dt_bias=None, dt_softplus=False,
            )
        else:
            # Pure-PyTorch SSD: canonical Euler input B_bar = dt * B, so the
            # input is scaled by dt here; the D skip uses the un-scaled xs.
            x_in = xs * dt.unsqueeze(-1)
            d_a = a[None, None, :] * dt  # (b, s, h) per-step log-decay
            pad = (self.chunk_size - s % self.chunk_size) % self.chunk_size
            if pad:
                x_in = F.pad(x_in, (0, 0, 0, 0, 0, pad))
                d_a = F.pad(d_a, (0, 0, 0, pad))
                bmat = F.pad(bmat, (0, 0, 0, 0, 0, pad))
                cmat = F.pad(cmat, (0, 0, 0, 0, 0, pad))
            y = _ssd_chunked(x_in, d_a, bmat, cmat, self.chunk_size)[:, :s]
            y = y + xs * self.D[None, None, :, None]

        y = y.reshape(b, s, self.inner_dim)
        y = y * F.silu(z)  # gated output
        return self.out_proj(y)
