"""KDA axis guards: construction, shape contract, causality, backward.

``kda`` wraps ``fla.layers.KimiDeltaAttention`` (Triton kernels), so these run
on CUDA -- the project's tests are GPU-mandatory and the fla chunk kernel has
no CPU path. The causality check mirrors the one documented for ``gdn``:
perturbing a strictly-future token must leave every earlier output byte-equal.

``kda`` is registered but POOL-EXCLUDED (see ``axes/attention/kda.py``); this
file is what makes "buildable and testable" true.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.model.axes.attention.kda import KDAAttention, fla_kda_available
from evolutionai.model.registry import AxisRegistry

DIM = 128
N_HEADS = 2
HEAD_DIM = 64
SEQ = 128

# No skipif: this project's tests are GPU-mandatory and a silently-skipped
# kernel test is worth nothing. Missing CUDA or missing fla is a FAILURE here.
pytestmark = [pytest.mark.unit]


def _require_env() -> None:
    assert torch.cuda.is_available(), "GPU-mandatory: fla's KDA kernels need CUDA"
    assert fla_kda_available(), "flash-linear-attention (KimiDeltaAttention) not importable"


def _axis() -> KDAAttention:
    _require_env()
    torch.manual_seed(0)
    return KDAAttention(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM).cuda().to(torch.bfloat16)


def test_kda_is_registered_and_buildable() -> None:
    _require_env()
    reg = AxisRegistry.attention()
    assert "kda" in reg.kinds()
    axis = reg.build_attention("kda", dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    assert isinstance(axis, KDAAttention)
    assert axis.is_fast_path


def test_kda_uses_the_k3_bounded_gate_not_kimi_linears() -> None:
    """``safe_gate`` init pins the K3 parameterisation: A_log starts at 0.

    fla inits ``A_log`` to ``log(U(1, 16))`` in the Kimi-Linear (unbounded)
    parameterisation and to zeros under ``safe_gate`` -- the K3 paper's
    ``A_h = 0``. This is the cheapest observable that says which one we built.
    """
    axis = _axis()
    assert axis.inner.safe_gate is True
    assert axis.inner.lower_bound == -5.0
    assert torch.all(axis.inner.A_log == 0), "A_log not zero-init -- not the K3 gate"


def test_kda_shape_contract_3d_and_4d() -> None:
    axis = _axis()
    x3 = torch.randn(2, SEQ, DIM, device="cuda", dtype=torch.bfloat16)
    assert axis(x3, None).shape == x3.shape

    x4 = torch.randn(2, N_HEADS, SEQ, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    assert axis(x4, None).shape == x4.shape


def test_kda_is_causal_no_future_leak() -> None:
    axis = _axis()
    axis.eval()
    x = torch.randn(1, SEQ, DIM, device="cuda", dtype=torch.bfloat16)
    t = SEQ // 2

    x_future = x.clone()
    x_future[0, t + 1, :] += 7.0

    with torch.no_grad():
        out = axis(x, None)
        out_future = axis(x_future, None)

    assert torch.equal(out[0, : t + 1], out_future[0, : t + 1]), (
        "kda leaks a future token into earlier positions"
    )
    assert not torch.equal(out[0, t + 1 :], out_future[0, t + 1 :])


def test_kda_backward_reaches_every_parameter() -> None:
    axis = _axis()
    axis.train()
    x = torch.randn(2, SEQ, DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    axis(x, None).float().pow(2).mean().backward()

    dead = [n for n, p in axis.named_parameters() if p.requires_grad and p.grad is None]
    assert not dead, f"parameters received no gradient: {dead}"
    assert x.grad is not None
