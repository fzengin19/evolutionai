"""Mamba selective state-space axis (Gu & Dao 2023).

The Mamba block replaces the qkv + softmax attention pipeline with a
selective state-space recurrence: input is projected to a gate ``z``
and a value stream ``x_in``, ``x_in`` passes through a depthwise
1D convolution followed by ``SiLU``, and the result drives a
diagonal SSM with input-dependent step size ``dt`` and state
transition ``A_disc = exp(dt * A)`` where ``A = -exp(A_log)`` is
strictly NEGATIVE (canonical S4D init, plan §5.0 invariant #8).
The selective step size is ``dt = softplus(x_act * exp(dt_log))``,
which is strictly positive for any real input (canonical Mamba
parametrisation). The block is gated by ``z`` and returned through
an output projection.

This is a reference Phase 2 implementation sufficient for axis
shape invariants; it is not a CUDA-fused kernel. ``is_fast_path`` is
``False`` because the recurrence is a Python ``for`` loop over the
sequence axis.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from evolutionai.core.interfaces.axes import AttentionAxis

__all__ = ["MambaAttention"]


class MambaAttention(AttentionAxis):
    """Mamba selective SSM block: input projection + depthwise conv + SiLU + selective scan + gate.

    Stability (plan §5.0 invariant #8):

    * ``A = -exp(A_log)`` is strictly negative, so ``A_disc = exp(dt * A)``
      lives in ``(0, 1)`` for any positive ``dt`` and the recurrence
      decays rather than grows.
    * ``dt = softplus(x_act * exp(dt_log))`` is strictly positive, which
      is the canonical Mamba parametrisation. A naive
      ``dt = x_act * dt_log`` would yield a *signed* delta (SiLU is not
      strictly positive), and a naive ``dt = x_act * exp(dt_log)`` would
      still be signed. softplus fixes both.
    * The selective-scan input contribution is canonical
      ``delta * B * x_t`` with ``B = identity``, i.e. ``b_step = delta``
      multiplied by ``x_t`` once (not twice — the previous
      ``(delta * x_act) * x_act`` form was a redundant
      ``delta * x^2`` collapse, not a canonical SSM contribution).
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        *,
        qk_norm: bool = False,
        norm_eps: float = 1e-6,
    ) -> None:
        nn.Module.__init__(self)
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.qk_norm = bool(qk_norm)
        self.norm_eps = float(norm_eps)
        self.in_proj = nn.Linear(self.dim, 2 * self.dim)
        # CAUSAL depthwise conv: left-pad by kernel_size-1 (=2) and slice
        # ``[..., :s]`` in forward so position t only sees inputs <= t.
        # ``padding=1`` (symmetric) would let out[t] read in[t+1] -- a
        # one-token future leak (the next-token objective would see its label).
        self._conv_pad = 2
        self.conv1d = nn.Conv1d(
            self.dim, self.dim, kernel_size=3, padding=self._conv_pad,
            groups=self.dim,
        )
        self.out_proj = nn.Linear(self.dim, self.dim)
        # Canonical S4D init: A_log = log(arange(1, dim+1)), A = -exp(A_log).
        # Storing the log keeps exp(A_log) > 0 even as A_log drifts during
        # training (no zero/sign-flip risk in fp32).
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.dim + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.dim))
        # dt is the *log* of the canonical step-size scale (not the
        # step-size itself). exp(dt_log) at forward time, then scaled by
        # x_act, then softplus'd, yields the strictly positive dt.
        # Initialising dt_log ~ Uniform(log(0.001), log(0.1)) puts the
        # step size in the canonical Mamba range.
        dt_log_min, dt_log_max = math.log(0.001), math.log(0.1)
        self.dt_log = nn.Parameter(torch.rand(self.dim) * (dt_log_max - dt_log_min) + dt_log_min)
        if self.qk_norm:
            self.q_norm = nn.Parameter(torch.ones(self.dim))
            self.k_norm = nn.Parameter(torch.ones(self.dim))

    @property
    def is_fast_path(self) -> bool:
        return False

    def forward(self, x: Tensor, position: object) -> Tensor:
        if x.dim() == 4:
            b, h, s, d_h = x.shape
            x_in = x.permute(0, 2, 1, 3).contiguous().view(b, s, h * d_h)
        else:
            x_in = x
        b, s, d = x_in.shape
        xz = self.in_proj(x_in)
        x_main, z = xz.chunk(2, dim=-1)
        x_conv = self.conv1d(x_main.transpose(1, 2))[..., :s].transpose(1, 2)
        if self.qk_norm:
            x_conv = x_conv * torch.rsqrt(x_conv.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
            x_conv = x_conv * self.q_norm
            z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
            z = z * self.k_norm
        x_act = F.silu(x_conv)
        # Canonical Mamba dt: softplus(x_act * exp(dt_log)) is strictly
        # positive for any real input. Verified by
        # tests/properties/test_mamba_stability.py::test_dt_strictly_positive.
        delta = F.softplus(x_act * torch.exp(self.dt_log))
        # A = -exp(A_log) is strictly negative; A_disc lives in (0, 1)
        # for any positive delta, so the recurrence decays rather than
        # grows. Verified by tests/properties/test_mamba_stability.py.
        a = -torch.exp(self.A_log)
        a_disc = torch.exp(delta * a)
        # Canonical selective-scan input contribution: delta * B * x_t
        # with B = identity. (Previously b_step = delta * x_act, then
        # multiplied by x_act again, which was a non-canonical
        # delta * x^2 collapse — the redundancy has been removed.)
        y = torch.zeros(b, d, device=x_act.device, dtype=x_act.dtype)
        ys: list[Tensor] = []
        for t in range(s):
            y = a_disc[:, t] * y + delta[:, t] * x_act[:, t]
            ys.append(y)
        y_seq = torch.stack(ys, dim=1)
        y_seq = y_seq + self.D * x_act
        out = self.out_proj(y_seq * F.silu(z))
        if x.dim() == 4:
            return out.view(b, s, h, d_h).permute(0, 2, 1, 3).contiguous()
        return out
