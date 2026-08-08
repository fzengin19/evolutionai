"""NorMuon Nesterov lookahead tests (base plan F0-4b).

Muon convention: ``buf = mu * buf + g``; effective gradient
``g_eff = g + mu * buf``; Newton-Schulz orthogonalizes ``g_eff``
(NOT the raw buffer). Locked by a two-step closed-form replay (a
single step cannot distinguish the variants -- Newton-Schulz is
scale-invariant and ``g_eff`` is proportional to ``g`` at t=1) and
a convergence sanity check on a tiny quadratic.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.training.optimizer._ns_iter import (
    newton_schulz,
    rms_matched_scale,
)
from evolutionai.training.optimizer.normuon import Normuon


def _require_gpu() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for optimizer verification")
    return torch.device("cuda")


@pytest.mark.unit
def test_two_step_closed_form_matches_nesterov_formula() -> None:
    """Replay two steps by hand with the documented formula; must match."""
    device = _require_gpu()
    torch.manual_seed(0)
    lr, mu = 0.02, 0.9  # mu = betas[0], the buffer coefficient
    p = torch.nn.Parameter(torch.randn(32, 48, device=device) * 0.02)
    g1 = torch.randn(32, 48, device=device)
    g2 = torch.randn(32, 48, device=device)
    expected = p.detach().clone()
    buf = torch.zeros_like(expected)
    for g in (g1, g2):
        buf = mu * buf + g
        g_eff = g + mu * buf
        update = newton_schulz(g_eff)
        expected = expected - rms_matched_scale(update, lr) * update

    opt = Normuon([p], lr=lr, betas=(mu, 0.95))
    for g in (g1, g2):
        opt.zero_grad(set_to_none=True)
        p.grad = g.clone()
        opt.step()
    assert torch.allclose(p.detach(), expected, atol=1e-6), (
        (p.detach() - expected).abs().max().item()
    )


@pytest.mark.unit
def test_second_step_differs_from_plain_momentum() -> None:
    """At t=2 the Nesterov direction must differ from NS(buf) -- the
    lookahead is real, not a re-labelling."""
    device = _require_gpu()
    torch.manual_seed(1)
    mu = 0.9
    g1 = torch.randn(16, 16, device=device)
    g2 = torch.randn(16, 16, device=device)
    buf = mu * torch.zeros_like(g1) + g1
    buf2 = mu * buf + g2
    plain = newton_schulz(buf2)
    nesterov = newton_schulz(g2 + mu * buf2)
    assert not torch.allclose(plain, nesterov, atol=1e-3)


@pytest.mark.unit
def test_converges_on_tiny_quadratic() -> None:
    """min ||W - A||_F^2: the loss must drop substantially in 100 steps."""
    device = _require_gpu()
    torch.manual_seed(2)
    target = torch.randn(24, 24, device=device)
    w = torch.nn.Parameter(torch.zeros(24, 24, device=device))
    opt = Normuon([w], lr=0.1)
    first = None
    last = None
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        loss = (w - target).pow(2).mean()
        if first is None:
            first = loss.item()
        loss.backward()
        opt.step()
        last = loss.item()
    assert last < 0.2 * first, (first, last)
