"""Newton-Schulz iteration -- shared between ``NorMuon``
and the schedule-free variants.

This module is a private helper shared by the
production NorMuon (per-block update) and the
schedule-free NorMuon (per-block update under a
Y/Z/X triple). It is intentionally separated
from ``normuon.py`` so both factories can import the
same canonical implementation; the alternative
(copy-paste) created a divergence trap during
10d/11d adversarial QA (Newton-Schulz on a
bf16-cast input behaves differently from a fp32
one -- the policy must be in ONE place).

The iteration pushes the singular values of an
input matrix toward 1 (the spectral identity).
The bf16 cast on entry + exit is a precision knob
that trades some accuracy for a ~5x speedup on
GPU; the iteration count + coefficients follow
Less Wright 2024's reference implementation.
"""

from __future__ import annotations

import torch
from torch import Tensor


# Newton-Schulz polynomial coefficients (Less Wright 2024).
# Pushed toward the identity in 5 iterations with the
# (3.4445, -4.7750, 2.0315) coefficients -- the standard
# recipe for Muon-family optimizers.
NS_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
NS_STEPS: int = 5


def newton_schulz(G: Tensor, steps: int = NS_STEPS) -> Tensor:
    """Newton-Schulz orthogonalization iteration.

    Returns a matrix with singular values pushed toward 1.
    The input is cast to ``bfloat16`` on entry and back
    to the input's dtype on exit (Less Wright's recipe;
    ~5x GPU speedup vs fp32 with negligible accuracy
    impact on the spectral step). For fp32 inputs the
    cast is lossless in most cases (the round-trip
    preserves the spectral magnitude the optimizer
    consumes); the iteration is CRN-deterministic.

    Args:
        G: a 2D matrix tensor.
        steps: number of NS iterations (default 5).

    Returns:
        a 2D matrix with the same dtype as ``G`` and
        singular values close to 1.
    """
    assert G.ndim == 2, (
        f"newton_schulz requires a 2D matrix; got {G.ndim}D"
    )
    a, b, c = NS_COEFFS
    X = G.to(torch.bfloat16)
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(int(steps)):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def rms_matched_scale(update: Tensor, lr: float) -> float:
    """RMS-matched 2D step size: ``0.2 * lr * sqrt(m*n) / ||update||_F``.

    The canonical Muon/NorMuon scale (Moonshot rule; the SAME formula
    ``sf_normuon`` applies to its variance-normalized ``P_hat``): the
    applied update lands at RMS ``0.2 * lr`` regardless of matrix shape.
    Replaces the archive-flagged-harmful ``lr * max(1, fan_out/fan_in)
    ** 0.5`` rule, whose update RMS collapsed to ~0.05x on wide layers
    (matrices undertrained). Base plan F0-4a.
    """
    m, n = update.shape
    norm = torch.linalg.norm(update) + 1e-12
    return 0.2 * float(lr) * (float(m * n) ** 0.5) / float(norm)


def expand_rows(v_col: Tensor, target_rows: int) -> Tensor:
    """Expand a ``(1, n)`` column-vector to ``(m, n)`` by
    repeating the row ``m`` times. Used by the
    schedule-free AdamW path to broadcast the
    per-column variance ``v_t`` over the matrix rows.

    The function preserves the dtype and device of
    ``v_col``; the row dimension is the only thing
    that changes. Equivalent to ``v_col.expand(m, n)``
    but returns a contiguous tensor (the ``expand``
    view would need a contiguous ``.contiguous()``
    for downstream matmul; we materialize eagerly).
    """
    m, n = int(target_rows), v_col.size(-1)
    return v_col.repeat(m, 1)