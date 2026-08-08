"""NorMuon 2D RMS-matched scale tests (base plan F0-4a).

The archive flagged ``lr * max(1, fan_out/fan_in) ** 0.5`` as harmful
(update RMS collapsed to ~0.05x on wide layers). The canonical rule --
the one sf_normuon already applies -- is ``0.2 * lr * sqrt(m*n) /
||update||_F``, which pins the applied update at RMS ``0.2 * lr``
regardless of matrix shape. These tests lock that rule into normuon.py
and embedding_aware_normuon.py on GPU.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.training.optimizer._ns_iter import rms_matched_scale
from evolutionai.training.optimizer.normuon import Normuon


def _require_gpu() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for optimizer scale measurement")
    return torch.device("cuda")


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(64, 64), (32, 256), (256, 32)])
def test_2d_update_rms_is_0_2_lr(shape) -> None:
    """One NorMuon step on a 2D param lands at RMS 0.2*lr for ANY shape.

    The old rule made the wide (32, 256) case ~0.05x of the square case;
    the RMS-matched rule makes all three identical by construction.
    """
    device = _require_gpu()
    torch.manual_seed(0)
    lr = 0.02
    p = torch.nn.Parameter(torch.randn(*shape, device=device) * 0.02)
    p.grad = torch.randn(*shape, device=device)
    before = p.detach().clone()
    opt = Normuon([p], lr=lr)
    opt.step()
    delta = (p.detach() - before)
    rms = delta.pow(2).mean().sqrt().item()
    assert abs(rms - 0.2 * lr) < 0.02 * 0.2 * lr, (shape, rms)


@pytest.mark.unit
def test_rms_matched_scale_formula() -> None:
    device = _require_gpu()
    update = torch.randn(48, 96, device=device)
    scale = rms_matched_scale(update, lr=0.1)
    expected = 0.2 * 0.1 * float(48 * 96) ** 0.5 / update.norm().item()
    assert abs(scale - expected) < 1e-6 * abs(expected)
    # The scaled update's Frobenius norm is exactly 0.2*lr*sqrt(m*n).
    scaled_norm = (scale * update).norm().item()
    assert abs(scaled_norm - 0.2 * 0.1 * float(48 * 96) ** 0.5) < 1e-3


@pytest.mark.unit
def test_1d_path_unchanged() -> None:
    """The bias/norm AdamW-like path is untouched by the 2D scale fix."""
    device = _require_gpu()
    torch.manual_seed(1)
    lr, beta1, beta2, eps = 0.02, 0.9, 0.95, 1e-8
    p = torch.nn.Parameter(torch.randn(64, device=device))
    g = torch.randn(64, device=device)
    p.grad = g.clone()
    before = p.detach().clone()
    opt = Normuon([p], lr=lr, momentum=beta1, betas=(beta1, beta2), eps=eps)
    opt.step()
    # First step closed form: buf = g; exp_avg_sq = (1-beta2) g^2;
    # delta = -lr * buf / (sqrt(exp_avg_sq) + eps).
    buf = g
    denom = ((1.0 - beta2) * g * g).sqrt() + eps
    expected = before - lr * buf / denom
    assert torch.allclose(p.detach(), expected, atol=1e-6)


@pytest.mark.unit
def test_embedding_aware_2d_path_uses_same_rule() -> None:
    device = _require_gpu()
    from evolutionai.training.optimizer.embedding_aware_normuon import (
        EmbeddingAwareNormuonFactory,
    )

    torch.manual_seed(2)
    lr = 0.02
    net = torch.nn.Linear(96, 48, bias=False).to(device)
    opt = EmbeddingAwareNormuonFactory(
        embed_params=set(), embed_policy="adam_route", embed_lr_mult=1.0,
    ).build(net, lr=lr, new_params=None, weight_decay=0.0)
    net.weight.grad = torch.randn_like(net.weight)
    before = net.weight.detach().clone()
    opt.step()
    rms = (net.weight.detach() - before).pow(2).mean().sqrt().item()
    assert abs(rms - 0.2 * lr) < 0.02 * 0.2 * lr, rms
