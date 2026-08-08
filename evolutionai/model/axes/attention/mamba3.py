"""Mamba-3 selective state-space axis (ICLR 2026, arXiv 2603.15569).

Mamba-3 keeps Mamba-2's scalar-per-head SSD structure but upgrades the
recurrence on two axes implemented here:

* **Exponential-trapezoidal discretisation** -- the state-input integral is
  a data-dependent convex combination of BOTH interval endpoints instead of
  Euler's single endpoint::

      h_t = alpha_t * h_{t-1} + beta_t * B_{t-1} x_{t-1} + gamma_t * B_t x_t
      alpha_t = exp(dt_t * A)                (decay, unchanged vs Mamba-2)
      beta_t  = (1 - lam_t) * dt_t * exp(dt_t * A)
      gamma_t = lam_t * dt_t                 (lam_t in [0, 1], data-dependent)

  ``lam_t = 1`` recovers Mamba-2's Euler update exactly -- the equivalence
  test pins this.
* **Complex/rotational state via data-dependent RoPE** -- a complex diagonal
  transition ``A + i*theta`` is equivalent to rotating the ``B`` and ``C``
  projections by the CUMULATIVE data-dependent angle ``phi_t = sum_{i<=t}
  dt_i * theta`` (paper Prop. 3.2.2). This restores state-tracking ability
  (parity / modular arithmetic) that real-diagonal SSMs cannot express.

Two pool variants (user decision 2026-07-21, the factory/predictor judges):

* ``Mamba3Attention`` -- the SISO form.
* ``Mamba3MIMOAttention`` -- the paper's rank-R **MIMO** update: ``B_t, C_t``
  widen to ``(n, R)`` while ``x_t`` keeps its SISO projection and is expanded
  to ``(p, R)`` by a learnable data-independent per-rank scale (the paper's
  parameter-matched strategy: additive ``h*p*R`` growth, not multiplicative);
  the ``(R, p)`` output collapses back to ``p`` with a second learnable
  per-rank combine. State update ``h_t = alpha h + B X^T`` raises the
  information injected per step through the SAME ``(n, p)`` state.

The paper also drops the depthwise conv (trapezoidal + B/C biases replace
it) -- these axes therefore have NO conv, with QK-style RMS norm + learnable
per-head channel biases on ``B`` and ``C`` (the paper's BC-norm).

Implementation strategy: the 3-term recurrence is linear in its injections,
so it decomposes into TWO standard SSD chunked scans sharing one decay
stream -- the ``gamma`` scan over ``(B_t, x_t)`` plus the ``beta`` scan over
the one-step-shifted ``(B_{t-1}, x_{t-1})`` -- reusing the verified
``_ssd_chunked`` kernel from the mamba2 axis unchanged. Verified against a
sequential reference in ``tests/unit/model/test_mamba3_ssd.py``.

Stability invariants (mirror mamba2, plan section 5.0 #8):

* ``A = -exp(A_log) < 0`` and ``dt = softplus(dt_raw + dt_bias) > 0`` so
  ``alpha_t`` lives in ``(0, 1)``.
* ``lam_t = sigmoid(raw + lam_bias)`` with ``lam_bias`` init +2.0: the axis
  is born NEAR the proven Euler regime (lam ~ 0.88) and learns to use the
  trapezoidal endpoint only if the data rewards it.
* Rotation angles start tiny (``dt`` * RoPE-style inverse-frequency init),
  so the axis is born near-mamba2 and drifts toward rotational dynamics
  smoothly. ``cos``/``sin`` of an unbounded cumulative angle are bounded by
  construction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from evolutionai.core.interfaces.axes import AttentionAxis
from evolutionai.model.axes.attention.mamba2 import (
    _segsum,
    _ssd_chunked,
    fused_ssd_available,
)

__all__ = ["Mamba3Attention", "Mamba3MIMOAttention"]


def _rotate_pairs(v: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply the transposed 2x2 block rotation R(phi)^T to the state dim.

    ``v`` is ``(b, s, h, n)`` with ``n`` even; ``cos``/``sin`` are
    ``(b, s, h, n // 2)``. Pairs are the interleaved (even, odd) channels,
    matching the block-diagonal rotation of the paper.
    """
    even = v[..., 0::2]
    odd = v[..., 1::2]
    out = torch.empty_like(v)
    out[..., 0::2] = even * cos + odd * sin
    out[..., 1::2] = odd * cos - even * sin
    return out


def _ssd_chunked_mimo(x: Tensor, a: Tensor, b: Tensor, c: Tensor, block_len: int) -> Tensor:
    """Rank-R generalisation of the chunked SSD scan.

    Args:
        x: ``(batch, len, heads, R, head_dim)`` -- rank-expanded, dt-scaled.
        a: ``(batch, len, heads)`` -- per-step log-decay.
        b, c: ``(batch, len, heads, R, state)``.
        block_len: chunk size; ``len`` must be a multiple of it.

    Returns:
        ``(batch, len, heads, R, head_dim)`` -- per-rank outputs; the caller
        collapses the rank dim with its learnable combine vector.

    The shared ``(state, head_dim)`` matrix state receives the SUM of the R
    rank-1 injections per step (``B_t X_t^T``); the output reads the same
    state through each of the R ``C`` columns.
    """
    bsz, length, heads, rank, head_dim = x.shape
    state = b.shape[-1]
    n_chunks = length // block_len
    xc = x.reshape(bsz, n_chunks, block_len, heads, rank, head_dim)
    ac = a.reshape(bsz, n_chunks, block_len, heads).permute(0, 3, 1, 2)  # (b,h,c,L)
    bc = b.reshape(bsz, n_chunks, block_len, heads, rank, state)
    cc = c.reshape(bsz, n_chunks, block_len, heads, rank, state)
    a_cumsum = torch.cumsum(ac, dim=-1)
    decay_l = torch.exp(_segsum(ac))
    y_diag = torch.einsum("bclhrn,bcshun,bhcls,bcshup->bclhrp", cc, bc, decay_l, xc)
    decay_states = torch.exp(a_cumsum[..., -1:] - a_cumsum)
    states = torch.einsum("bclhun,bhcl,bclhup->bchpn", bc, decay_states, xc)
    init = torch.zeros_like(states[:, :1])
    states = torch.cat([init, states], dim=1)
    decay_chunk = torch.exp(_segsum(F.pad(a_cumsum[..., -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states = new_states[:, :-1]
    state_decay_out = torch.exp(a_cumsum)
    y_off = torch.einsum("bclhrn,bchpn,bhcl->bclhrp", cc, states, state_decay_out)
    return (y_diag + y_off).reshape(bsz, length, heads, rank, head_dim)


class Mamba3Attention(AttentionAxis):
    """Mamba-3 SSD block: 6-way in-proj -> BC-norm+bias -> rotary trapezoidal
    SSD scan (two shared-decay chunked scans) -> gate.

    Interface matches every attention axis: ``__init__(dim, n_heads,
    head_dim, *, qk_norm=...)`` and ``forward(x, position)`` accepting 3-D
    ``(b, s, dim)`` or head-split 4-D input. ``position`` is ignored -- the
    rotational state carries position implicitly, so mamba3 pairs with NoPE
    like the other recurrence axes.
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
    ) -> None:
        nn.Module.__init__(self)
        if d_state % 2:
            raise ValueError(f"mamba3 d_state must be even for rotation pairs; got {d_state}")
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.n_heads * self.head_dim
        self.d_state = int(d_state)
        self.chunk_size = int(chunk_size)
        self.qk_norm = bool(qk_norm)
        self.norm_eps = float(norm_eps)

        # in_proj -> z (inner) | x (inner) | B (h*n) | C (h*n) | dt (h) | lam (h)
        self.in_proj = nn.Linear(
            self.dim,
            2 * self.inner_dim + 2 * self.n_heads * self.d_state + 2 * self.n_heads,
            bias=False,
        )
        # Scalar-per-head transition, canonical Mamba-2 init (A in [-16, -1]).
        self.A_log = nn.Parameter(torch.log(torch.empty(self.n_heads).uniform_(1.0, 16.0)))
        self.D = nn.Parameter(torch.ones(self.n_heads))
        dt_min, dt_max = 1e-3, 1e-1
        dt = torch.exp(
            torch.empty(self.n_heads).uniform_(0.0, 1.0)
            * (torch.log(torch.tensor(dt_max)) - torch.log(torch.tensor(dt_min)))
            + torch.log(torch.tensor(dt_min))
        ).clamp_min(1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inv_softplus(dt)
        # Trapezoidal endpoint weight: born near Euler (sigmoid(2) ~ 0.88).
        self.lam_bias = nn.Parameter(torch.full((self.n_heads,), 2.0))
        # Rotation frequencies per head/pair, RoPE-style inverse-frequency
        # init; the per-step angle is dt_t * theta (data-dependent via dt).
        half = self.d_state // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(half, dtype=torch.float32) / max(half, 1)))
        self.theta_log = nn.Parameter(torch.log(inv_freq).unsqueeze(0).repeat(self.n_heads, 1))
        # Paper's BC-norm: RMS over the state dim + learnable per-head
        # channel scale and bias (the bias also stands in for the removed
        # depthwise conv).
        self.b_scale = nn.Parameter(torch.ones(self.n_heads, self.d_state))
        self.b_bias = nn.Parameter(torch.zeros(self.n_heads, self.d_state))
        self.c_scale = nn.Parameter(torch.ones(self.n_heads, self.d_state))
        self.c_bias = nn.Parameter(torch.zeros(self.n_heads, self.d_state))
        self.out_proj = nn.Linear(self.inner_dim, self.dim, bias=False)
        if self.qk_norm:
            self.x_norm = nn.Parameter(torch.ones(self.head_dim))
            self.z_norm = nn.Parameter(torch.ones(self.inner_dim))

    @property
    def is_fast_path(self) -> bool:
        # Two vectorised chunked-matmul scans, no Python loop over the
        # sequence -- a fast path by the axis contract.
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
        z, xs, bmat, cmat, dt, lam = torch.split(
            proj,
            [self.inner_dim, self.inner_dim, h * n, h * n, h, h],
            dim=-1,
        )
        xs = F.silu(xs).reshape(b, s, h, p)
        bmat = bmat.reshape(b, s, h, n)
        cmat = cmat.reshape(b, s, h, n)
        # BC-norm (paper): RMS over the state dim, then per-head channel
        # scale + bias.
        bmat = bmat * torch.rsqrt(bmat.pow(2).mean(-1, keepdim=True) + self.norm_eps)
        bmat = bmat * self.b_scale + self.b_bias
        cmat = cmat * torch.rsqrt(cmat.pow(2).mean(-1, keepdim=True) + self.norm_eps)
        cmat = cmat * self.c_scale + self.c_bias
        if self.qk_norm:
            xs = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + self.norm_eps)
            xs = xs * self.x_norm
            z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + self.norm_eps)
            z = z * self.z_norm

        dt = F.softplus(dt + self.dt_bias)  # (b, s, h) > 0
        lam = torch.sigmoid(lam + self.lam_bias)  # (b, s, h) in (0, 1)
        a = -torch.exp(self.A_log)  # (h,) < 0
        d_a = a[None, None, :] * dt  # (b, s, h) per-step log-decay

        # Cumulative data-dependent rotation angle phi_t = cumsum(dt * theta).
        theta = torch.exp(self.theta_log)  # (h, n/2) > 0
        phi = torch.cumsum(dt.unsqueeze(-1) * theta[None, None, :, :], dim=1)
        cos, sin = torch.cos(phi), torch.sin(phi)
        b_rot = _rotate_pairs(bmat, cos, sin)
        c_rot = _rotate_pairs(cmat, cos, sin)

        # Trapezoidal coefficients.
        alpha_decay = torch.exp(d_a)  # (b, s, h)
        gamma = lam * dt
        beta = (1.0 - lam) * dt * alpha_decay

        # Scan 2's shifted stream: inject beta_t * B_{t-1} x_{t-1}.
        x_prev = F.pad(xs[:, :-1], (0, 0, 0, 0, 1, 0))
        b_prev = F.pad(b_rot[:, :-1], (0, 0, 0, 0, 1, 0))

        if fused_ssd_available() and x.is_cuda:
            # Fused fast path: the mamba2 Triton kernel scales the input by
            # dt internally (B_bar = dt * B) while decaying by exp(dt * A).
            # We need gamma * B x and beta * B_prev x_prev under the SAME
            # dt-decay, so pre-divide the injections by dt:
            # gamma/dt = lam and beta/dt = (1 - lam) * exp(dt * A).
            from evolutionai.model.axes.attention.mamba2 import (
                _mamba_chunk_scan_combined,
            )

            x1 = xs * lam.unsqueeze(-1)
            x2 = x_prev * ((1.0 - lam) * alpha_decay).unsqueeze(-1)
            y = _mamba_chunk_scan_combined(
                x1,
                dt,
                a,
                b_rot,
                c_rot,
                self.chunk_size,
                D=None,
                z=None,
                dt_bias=None,
                dt_softplus=False,
            )
            y = y + _mamba_chunk_scan_combined(
                x2,
                dt,
                a,
                b_prev,
                c_rot,
                self.chunk_size,
                D=None,
                z=None,
                dt_bias=None,
                dt_softplus=False,
            )
            y = y + xs * self.D[None, None, :, None]
            y = y.reshape(b, s, self.inner_dim)
            y = y * F.silu(z)
            return self.out_proj(y)

        # Pure-PyTorch fallback: two shared-decay chunked scans.
        # Scan 1 (current endpoint): inject gamma_t * B_t x_t.
        x_gamma = xs * gamma.unsqueeze(-1)
        x_beta = x_prev * beta.unsqueeze(-1)

        pad = (self.chunk_size - s % self.chunk_size) % self.chunk_size
        if pad:
            x_gamma = F.pad(x_gamma, (0, 0, 0, 0, 0, pad))
            x_beta = F.pad(x_beta, (0, 0, 0, 0, 0, pad))
            d_a = F.pad(d_a, (0, 0, 0, pad))
            b_rot = F.pad(b_rot, (0, 0, 0, 0, 0, pad))
            b_prev = F.pad(b_prev, (0, 0, 0, 0, 0, pad))
            c_rot = F.pad(c_rot, (0, 0, 0, 0, 0, pad))
        y = _ssd_chunked(x_gamma, d_a, b_rot, c_rot, self.chunk_size)[:, :s]
        y = y + _ssd_chunked(x_beta, d_a, b_prev, c_rot, self.chunk_size)[:, :s]
        y = y + xs * self.D[None, None, :, None]

        y = y.reshape(b, s, self.inner_dim)
        y = y * F.silu(z)  # gated output
        return self.out_proj(y)


class Mamba3MIMOAttention(AttentionAxis):
    """Mamba-3 rank-R MIMO variant (paper section on MIMO; R=4 default).

    Registered in the axis registry but POOL-EXCLUDED until the step-time
    gate passes (see the experiment backlog, 2026-07-21): the MIMO payoff is
    decode-time arithmetic intensity, which the pure-PyTorch training probe
    cannot observe, while its scan cost is real. Parameter-matched strategy
    from the paper: ``B``/``C`` projections widen to rank R; ``x`` keeps its
    SISO projection and is expanded per rank by a learnable data-independent
    scale; the per-rank outputs collapse back with a learnable combine.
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
        rank: int = 4,
    ) -> None:
        nn.Module.__init__(self)
        if d_state % 2:
            raise ValueError(f"mamba3 d_state must be even for rotation pairs; got {d_state}")
        if rank < 1:
            raise ValueError(f"mamba3 MIMO rank must be >= 1; got {rank}")
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.n_heads * self.head_dim
        self.d_state = int(d_state)
        self.chunk_size = int(chunk_size)
        self.rank = int(rank)
        self.qk_norm = bool(qk_norm)
        self.norm_eps = float(norm_eps)

        # in_proj -> z | x | B (h*R*n) | C (h*R*n) | dt (h) | lam (h)
        self.in_proj = nn.Linear(
            self.dim,
            2 * self.inner_dim + 2 * self.n_heads * self.rank * self.d_state + 2 * self.n_heads,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.log(torch.empty(self.n_heads).uniform_(1.0, 16.0)))
        self.D = nn.Parameter(torch.ones(self.n_heads))
        dt_min, dt_max = 1e-3, 1e-1
        dt = torch.exp(
            torch.empty(self.n_heads).uniform_(0.0, 1.0)
            * (torch.log(torch.tensor(dt_max)) - torch.log(torch.tensor(dt_min)))
            + torch.log(torch.tensor(dt_min))
        ).clamp_min(1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.lam_bias = nn.Parameter(torch.full((self.n_heads,), 2.0))
        half = self.d_state // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(half, dtype=torch.float32) / max(half, 1)))
        self.theta_log = nn.Parameter(torch.log(inv_freq).unsqueeze(0).repeat(self.n_heads, 1))
        # BC-norm scale/bias per (head, rank, state channel).
        self.b_scale = nn.Parameter(torch.ones(self.n_heads, self.rank, self.d_state))
        self.b_bias = nn.Parameter(torch.zeros(self.n_heads, self.rank, self.d_state))
        self.c_scale = nn.Parameter(torch.ones(self.n_heads, self.rank, self.d_state))
        self.c_bias = nn.Parameter(torch.zeros(self.n_heads, self.rank, self.d_state))
        # Rank expand / collapse (paper's parameter-matched additive growth).
        self.x_rank_scale = nn.Parameter(torch.ones(self.n_heads, self.rank, self.head_dim))
        self.y_rank_combine = nn.Parameter(
            torch.full((self.n_heads, self.rank, self.head_dim), 1.0 / float(self.rank))
        )
        self.out_proj = nn.Linear(self.inner_dim, self.dim, bias=False)
        if self.qk_norm:
            self.x_norm = nn.Parameter(torch.ones(self.head_dim))
            self.z_norm = nn.Parameter(torch.ones(self.inner_dim))

    @property
    def is_fast_path(self) -> bool:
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
        h, p, n, r = self.n_heads, self.head_dim, self.d_state, self.rank
        proj = self.in_proj(x)
        z, xs, bmat, cmat, dt, lam = torch.split(
            proj,
            [self.inner_dim, self.inner_dim, h * r * n, h * r * n, h, h],
            dim=-1,
        )
        xs = F.silu(xs).reshape(b, s, h, p)
        bmat = bmat.reshape(b, s, h, r, n)
        cmat = cmat.reshape(b, s, h, r, n)
        bmat = bmat * torch.rsqrt(bmat.pow(2).mean(-1, keepdim=True) + self.norm_eps)
        bmat = bmat * self.b_scale + self.b_bias
        cmat = cmat * torch.rsqrt(cmat.pow(2).mean(-1, keepdim=True) + self.norm_eps)
        cmat = cmat * self.c_scale + self.c_bias
        if self.qk_norm:
            xs = xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + self.norm_eps)
            xs = xs * self.x_norm
            z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + self.norm_eps)
            z = z * self.z_norm

        dt = F.softplus(dt + self.dt_bias)
        lam = torch.sigmoid(lam + self.lam_bias)
        a = -torch.exp(self.A_log)
        d_a = a[None, None, :] * dt

        theta = torch.exp(self.theta_log)
        phi = torch.cumsum(dt.unsqueeze(-1) * theta[None, None, :, :], dim=1)
        cos = torch.cos(phi).unsqueeze(3)  # (b, s, h, 1, n/2) -> broadcast over rank
        sin = torch.sin(phi).unsqueeze(3)
        b_rot = _rotate_pairs(bmat, cos, sin)
        c_rot = _rotate_pairs(cmat, cos, sin)

        # Rank-expand x: (b, s, h, r, p) via the learnable per-rank scale.
        x_rank = xs.unsqueeze(3) * self.x_rank_scale[None, None, :, :, :]

        alpha_decay = torch.exp(d_a)
        gamma = lam * dt
        beta = (1.0 - lam) * dt * alpha_decay

        x_gamma = x_rank * gamma[..., None, None]
        x_prev = F.pad(x_rank[:, :-1], (0, 0, 0, 0, 0, 0, 1, 0))
        b_prev = F.pad(b_rot[:, :-1], (0, 0, 0, 0, 0, 0, 1, 0))
        x_beta = x_prev * beta[..., None, None]

        pad = (self.chunk_size - s % self.chunk_size) % self.chunk_size
        if pad:
            x_gamma = F.pad(x_gamma, (0, 0, 0, 0, 0, 0, 0, pad))
            x_beta = F.pad(x_beta, (0, 0, 0, 0, 0, 0, 0, pad))
            d_a = F.pad(d_a, (0, 0, 0, pad))
            b_rot = F.pad(b_rot, (0, 0, 0, 0, 0, 0, 0, pad))
            b_prev = F.pad(b_prev, (0, 0, 0, 0, 0, 0, 0, pad))
            c_rot = F.pad(c_rot, (0, 0, 0, 0, 0, 0, 0, pad))
        y_rank = _ssd_chunked_mimo(x_gamma, d_a, b_rot, c_rot, self.chunk_size)[:, :s]
        y_rank = y_rank + _ssd_chunked_mimo(x_beta, d_a, b_prev, c_rot, self.chunk_size)[:, :s]
        # Collapse ranks with the learnable combine, then the D skip.
        y = (y_rank * self.y_rank_combine[None, None, :, :, :]).sum(dim=3)
        y = y + xs * self.D[None, None, :, None]

        y = y.reshape(b, s, self.inner_dim)
        y = y * F.silu(z)
        return self.out_proj(y)
