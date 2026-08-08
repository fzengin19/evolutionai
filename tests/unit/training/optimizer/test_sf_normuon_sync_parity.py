"""Parity + host-sync guard for the SFNorMuon step() hot path.

Two per-parameter host syncs were removed from
``_SFNorMuonImpl.step``:

  1. ``c_t = float((eta_t*eta_t) / max(float(state["s"].item()), 1e-12))``
     -> ``c_t = (eta_t*eta_t) / torch.clamp(state["s"], min=1e-12)``
  2. ``eta_hat_t = 0.2*eta_t*(float(fan_out*fan_in)**0.5) / float(p_hat_norm)``
     -> ``eta_hat_t = 0.2*eta_t*math.sqrt(fan_out*fan_in) / p_hat_norm``

Both now stay 0-dim DEVICE tensors. The only numeric change is the
scalar precision of ``c_t`` / ``eta_hat_t`` (old: float64 python
scalar; new: fp32 device tensor); the surrounding tensor math is
byte-identical. This test asserts:

  * parity within 1e-6 against a reference that replicates the step
    body VERBATIM (reusing ``newton_schulz`` / ``expand_rows``) and
    differs ONLY in the two scalar lines (the old float()/.item()
    form) -- on BOTH CPU and CUDA, for a 2D and a 1D parameter;
  * ``step()`` performs ZERO ``torch.Tensor.item()`` calls.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.training.optimizer._ns_iter import (
    NS_STEPS,
    expand_rows,
    newton_schulz,
)
from evolutionai.training.optimizer.sf_normuon import _SFNorMuonImpl

# Hyper-parameters shared by the optimizer under test and the
# reference. Non-default values exercise the wd-on-Z term and both
# beta paths.
_LR = 0.01
_WD = 0.05
_BETA1 = 0.9
_BETA2 = 0.95
_MU = 0.8
_EPS = 1e-8
_WARMUP = 0
_STEPS = 10


class _RefState:
    """Per-parameter reference bookkeeping (Y/Z/X/s/m/v/step)."""

    def __init__(self, p: torch.Tensor) -> None:
        self.y = p.detach().clone()
        self.z = p.detach().clone()
        self.x = p.detach().clone()
        self.s = torch.zeros((), device=p.device, dtype=p.dtype)
        self.m: torch.Tensor | None = None
        self.v: torch.Tensor | None = None
        self.step = 0


def _ref_update(p: torch.Tensor, g: torch.Tensor, st: _RefState) -> None:
    """Reference step body: byte-identical to the production step
    EXCEPT the two scalar lines use the OLD float()/.item() form.
    """
    eta = _LR
    wd = _WD
    beta1 = _BETA1
    beta2 = _BETA2
    mu = _MU
    eps = _EPS
    warmup = _WARMUP
    st.step += 1
    t = st.step
    eta_t = eta * min(1.0, t / float(warmup)) if warmup > 0 else eta
    st.s = st.s + eta_t * eta_t
    # OLD sync 1: float64 python scalar.
    c_t = float((eta_t * eta_t) / max(float(st.s.item()), 1e-12))
    if g.ndim == 2:
        if st.m is None:
            st.m = torch.zeros_like(p)
        st.m.mul_(mu).add_(g, alpha=(1.0 - mu))
        P_t = newton_schulz(st.m, steps=NS_STEPS)
        if st.v is None:
            st.v = torch.zeros(
                (1, P_t.size(-1)), device=p.device, dtype=p.dtype,
            )
        st.v.mul_(beta2).add_(
            (P_t * P_t).mean(dim=0, keepdim=True), alpha=(1.0 - beta2),
        )
        v_broadcast = expand_rows(st.v, P_t.size(0))
        P_hat_t = P_t / (torch.sqrt(v_broadcast) + eps)
        fan_out, fan_in = p.shape
        p_hat_norm = torch.linalg.norm(P_hat_t) + 1e-12
        # OLD sync 2: float64 python scalar.
        eta_hat_t = 0.2 * eta_t * (
            float(fan_out * fan_in) ** 0.5
        ) / float(p_hat_norm)
        st.z = st.z - eta_t * wd * st.z - eta_hat_t * P_hat_t
    else:
        if st.m is None:
            st.m = torch.zeros_like(p)
        st.m.mul_(beta1).add_(g, alpha=(1.0 - beta1))
        if st.v is None:
            st.v = torch.zeros_like(p)
        st.v.mul_(beta2).addcmul_(g, g, value=(1.0 - beta2))
        bc1 = 1.0 - (beta1 ** t)
        bc2 = 1.0 - (beta2 ** t)
        m_hat = st.m / bc1
        v_hat = st.v / bc2
        P_hat_t = m_hat / (torch.sqrt(v_hat) + eps)
        eta_hat_t = eta_t
        st.z = st.z - eta_t * wd * st.z - eta_hat_t * P_hat_t
    st.x = (1.0 - c_t) * st.x + c_t * st.z
    st.y = (1.0 - beta1) * st.z + beta1 * st.x
    p.data.copy_(st.x)


def _make_params(device: torch.device) -> list[torch.nn.Parameter]:
    """A 2D param (exercises sync 1 + sync 2) and a 1D param
    (exercises sync 1 only), O(1)-magnitude so scalar-precision
    divergence stays well inside 1e-6.
    """
    gen = torch.Generator(device="cpu").manual_seed(1234)
    w2d = torch.randn(6, 4, generator=gen)
    w1d = torch.randn(5, generator=gen)
    return [
        torch.nn.Parameter(w2d.to(device)),
        torch.nn.Parameter(w1d.to(device)),
    ]


def _fixed_grad(p: torch.Tensor, k: int) -> torch.Tensor:
    """Deterministic per-step gradient (CRN across both legs)."""
    gen = torch.Generator(device="cpu").manual_seed(100 + k)
    return torch.randn(*p.shape, generator=gen).to(p.device)


def _run_parity(device: torch.device) -> None:
    opt_params = _make_params(device)
    ref_params = [
        torch.nn.Parameter(p.detach().clone()) for p in opt_params
    ]
    opt = _SFNorMuonImpl(
        opt_params, lr=_LR, weight_decay=_WD, beta1=_BETA1,
        beta2=_BETA2, mu=_MU, eps=_EPS, warmup=_WARMUP,
    )
    ref_states = [_RefState(p) for p in ref_params]
    for k in range(_STEPS):
        for p in opt_params:
            p.grad = _fixed_grad(p, k)
        opt.step()
        for p in opt_params:
            p.grad = None
        for p, st in zip(ref_params, ref_states):
            g = _fixed_grad(p, k)
            _ref_update(p, g, st)
    for i, (op, rp, st) in enumerate(
        zip(opt_params, ref_params, ref_states)
    ):
        assert torch.allclose(op.data, rp.data, atol=1e-6, rtol=0), (
            f"param {i}: p.data diverged"
        )
        opt_state = opt.state[op]
        for key, ref_val in (
            ("x", st.x), ("y", st.y), ("z", st.z), ("s", st.s),
        ):
            assert torch.allclose(
                opt_state[key], ref_val, atol=1e-6, rtol=0,
            ), f"param {i}: state[{key!r}] diverged"


def test_sync_removal_parity_cpu() -> None:
    _run_parity(torch.device("cpu"))


def test_sync_removal_parity_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory per repo rules")
    _run_parity(torch.device("cuda"))


def _run_no_host_sync(device: torch.device) -> None:
    params = _make_params(device)
    opt = _SFNorMuonImpl(
        params, lr=_LR, weight_decay=_WD, beta1=_BETA1,
        beta2=_BETA2, mu=_MU, eps=_EPS, warmup=_WARMUP,
    )
    # Warm the first step (state init) OUTSIDE the counted region so
    # the guard measures the steady-state hot path.
    for p in params:
        p.grad = _fixed_grad(p, 0)
    opt.step()

    calls = {"n": 0}
    real_item = torch.Tensor.item

    def _counting_item(self):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        return real_item(self)

    for p in params:
        p.grad = _fixed_grad(p, 1)
    # Monkeypatch torch (NOT an evolutionai symbol) only for the
    # duration of one counted step().
    torch.Tensor.item = _counting_item  # type: ignore[method-assign]
    try:
        opt.step()
    finally:
        torch.Tensor.item = real_item  # type: ignore[method-assign]
    assert calls["n"] == 0, (
        f"step() performed {calls['n']} host sync(s) via .item()"
    )


def test_step_performs_no_host_sync_cpu() -> None:
    _run_no_host_sync(torch.device("cpu"))


def test_step_performs_no_host_sync_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory per repo rules")
    _run_no_host_sync(torch.device("cuda"))
