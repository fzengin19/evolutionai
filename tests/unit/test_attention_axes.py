"""Attention-axis unit tests (plan §3.1, §6 Faz 2)."""

from __future__ import annotations

import pytest
import torch
from evolutionai.model.axes.attention import (
    DifferentialAttention,
    MambaAttention,
    ReLU2Attention,
    SigmoidAttention,
    SoftmaxAttention,
    SparseAttention,
)
from torch import Tensor

DIM = 64
N_HEADS = 4
HEAD_DIM = 16  # 64 = 4 * 16
SEQ_LEN = 8
BATCH = 2


@pytest.fixture
def q_tensor() -> Tensor:
    return torch.randn(BATCH, N_HEADS, SEQ_LEN, HEAD_DIM)


@pytest.fixture
def position() -> Tensor:
    return torch.randn(BATCH, SEQ_LEN, DIM)


@pytest.mark.unit
@pytest.mark.parametrize(
    "attn_cls",
    [
        SoftmaxAttention,
        ReLU2Attention,
        DifferentialAttention,
        SigmoidAttention,
        SparseAttention,
        MambaAttention,
    ],
)
def test_forward_preserves_shape(q_tensor: Tensor, position: Tensor, attn_cls: type) -> None:
    """Attention.forward(x, position).shape == x.shape."""
    attn = attn_cls(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    out = attn(q_tensor, position)
    assert out.shape == q_tensor.shape


@pytest.mark.unit
@pytest.mark.parametrize(
    "attn_cls",
    [
        SoftmaxAttention,
        ReLU2Attention,
        DifferentialAttention,
        SigmoidAttention,
        SparseAttention,
        MambaAttention,
    ],
)
def test_forward_output_finite(q_tensor: Tensor, position: Tensor, attn_cls: type) -> None:
    """Attention output contains no NaN/Inf."""
    attn = attn_cls(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    out = attn(q_tensor, position)
    assert torch.isfinite(out).all()


@pytest.mark.unit
@pytest.mark.parametrize(
    "attn_cls",
    [
        SoftmaxAttention,
        ReLU2Attention,
        DifferentialAttention,
        SigmoidAttention,
        SparseAttention,
        MambaAttention,
    ],
)
def test_is_fast_path_returns_bool(q_tensor: Tensor, position: Tensor, attn_cls: type) -> None:
    """Every attention exposes is_fast_path property returning a bool."""
    attn = attn_cls(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    assert isinstance(attn.is_fast_path, bool)


@pytest.mark.unit
@pytest.mark.parametrize(
    "attn_cls",
    [
        SoftmaxAttention,
        ReLU2Attention,
        DifferentialAttention,
        SigmoidAttention,
        SparseAttention,
        MambaAttention,
    ],
)
def test_qk_norm_flag_does_not_crash(q_tensor: Tensor, position: Tensor, attn_cls: type) -> None:
    """qk_norm=True must not raise at init or forward."""
    attn = attn_cls(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM, qk_norm=True)
    out = attn(q_tensor, position)
    assert out.shape == q_tensor.shape


@pytest.mark.unit
def test_softmax_is_fast_path(q_tensor: Tensor, position: Tensor) -> None:
    """Softmax attention uses SDPA → is_fast_path = True."""
    attn = SoftmaxAttention(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    assert attn.is_fast_path is True


@pytest.mark.unit
def test_mamba_is_not_fast_path(q_tensor: Tensor, position: Tensor) -> None:
    """Mamba has a custom kernel → is_fast_path = False."""
    attn = MambaAttention(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM)
    assert attn.is_fast_path is False


@pytest.mark.unit
def test_isinstance_attention_axis_abc(q_tensor: Tensor, position: Tensor) -> None:
    from evolutionai.core.interfaces.axes import AttentionAxis as ABC

    for cls in (
        SoftmaxAttention,
        ReLU2Attention,
        DifferentialAttention,
        SigmoidAttention,
        SparseAttention,
        MambaAttention,
    ):
        assert issubclass(cls, ABC)


@pytest.mark.unit
@pytest.mark.parametrize(
    "attn_cls",
    [
        SoftmaxAttention,
        DifferentialAttention,
        SparseAttention,
        ReLU2Attention,
        SigmoidAttention,
    ],
)
def test_autoregressive_axes_mask_future_positions(
    q_tensor: Tensor, position: Tensor, attn_cls: type,
) -> None:
    """Real-flow GPU test: perturb a token at a future position and assert
    that the output at all positions strictly BEFORE the perturbation is
    UNCHANGED.

    This is the load-bearing correctness check for the next-token
    language-modelling contract (plan §3.1; ``evolutionai.data.corpus``
    emits ``(input, input shifted by one)``). Without a causal mask the
    bilinear softmax / ReLU / sigmoid / sparse / differential axes all
    leak the label forward into the loss; the test enforces the
    fix landed in this commit.

    Mamba is intentionally excluded -- its recurrent scan is causal by
    construction and does not pass through ``_attend``.

    GPU-mandatory: the test runs on CUDA. Skipped (not failed) on CPU
    so a CPU-only CI does not produce a false positive.
    """
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for real-flow attention correctness test")
    device = torch.device("cuda")
    attn = attn_cls(dim=DIM, n_heads=N_HEADS, head_dim=HEAD_DIM).to(device)
    attn.eval()
    q = q_tensor.to(device)
    pos = position.to(device)
    t_perturb = SEQ_LEN // 2
    torch.manual_seed(0)
    out_base = attn(q, pos)
    # Perturb the K stream at FUTURE positions only (q is left untouched
    # so attention output at past positions can only change via k). If
    # causal masking works, the perturbed k positions are masked out of
    # every softmax / ReLU / sigmoid / sparse weight computation at
    # past query positions, so the past output is invariant.
    # IMPORTANT: we feed a fresh input to ``_run_forward_3d`` because
    # the test attention's ``qkv`` is a Linear over the input; perturbing
    # ``q`` directly would also perturb ``k`` (via the qkv linear) and
    # mask leak vs. qkv-leak cannot be disentangled. The cleanest
    # approach is to perturb the input at future positions only -- the
    # qkv linear then propagates the perturbation to BOTH q and k future
    # slices, but the mask must still hide them from past queries.
    torch.manual_seed(1)
    x_in = torch.randn(BATCH, SEQ_LEN, DIM, device=device)
    x_in_perturbed = x_in.clone()
    x_in_perturbed[:, t_perturb:, :] = x_in_perturbed[:, t_perturb:, :] + 1e3
    out_base_in = attn(x_in, pos)
    out_perturbed_in = attn(x_in_perturbed, pos)
    past_diff = (out_base_in[..., :t_perturb, :] - out_perturbed_in[..., :t_perturb, :]).abs().max().item()
    assert past_diff == 0.0, (
        f"{attn_cls.__name__} leaks future information into past positions "
        f"(max abs diff at positions < {t_perturb}: {past_diff:.3e}); "
        "next-token objective is degenerate without a causal mask"
    )
