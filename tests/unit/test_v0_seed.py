"""Faz 1 unit tests — V0 seed sanity checks.

Master plan §17 Faz 1 exit criteria:
  - Param count ≈ 4.20M (±5%)
  - Uniform kuark config across layers (V0 invariant)
  - 5-step forward/backward finite under FP16
  - Embedding share matches §4.2

CPU-only tests are unmarked; GPU tests require `requires_gpu`.
"""
from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from mind.config import MODEL
from mind.model.mind_model import MindModel
from tests.conftest import requires_gpu


def _make_model(**overrides):
    kwargs = dict(
        vocab_size=MODEL.vocab_size,
        dim=MODEL.dim,
        n_layers=MODEL.n_layers,
        n_heads=MODEL.n_heads,
        head_dim=MODEL.head_dim,
        ffn_mult=MODEL.ffn_mult,
        max_seq_len=MODEL.max_seq_len,
        tied_embeddings=MODEL.tied_embeddings,
        position_kind=MODEL.position_kind,
        attention_kind=MODEL.attention_kind,
        ffn_kind=MODEL.ffn_kind,
        norm_kind=MODEL.norm_kind,
        cross_layer_kind=MODEL.cross_layer_kind,
    )
    kwargs.update(overrides)
    return MindModel(**kwargs)


# ---------- CPU tests ----------

def test_v0_param_count_within_tolerance():
    model = _make_model()
    n = model.num_params
    target = 4_200_000
    assert int(target * 0.95) <= n <= int(target * 1.05), (
        f"params={n:,} outside ±5% of target {target:,}"
    )


def test_v0_embedding_share():
    model = _make_model()
    emb = model.tok_embed.weight.numel()
    total = model.num_params
    share = emb / total
    # §4.2: 3.34M / 4.20M ≈ 79.5%
    assert 0.74 < share < 0.86, f"embedding share={share:.3f} outside [0.74, 0.86]"


def test_v0_uniform_kuark_config():
    model = _make_model()
    summary = model.kuark_summary()
    assert summary["n_layers"] == MODEL.n_layers
    for axis in ("position", "attention", "ffn", "norm", "cross_layer"):
        assert summary["uniform"][axis] is not None, (
            f"axis {axis} is not uniform across layers"
        )


def test_v0_tied_embeddings_no_lm_head_parameter():
    model = _make_model(tied_embeddings=True)
    assert model.lm_head is None
    # Tied: lm_head weight is the embedding weight itself; ensure no duplicate
    emb_id = id(model.tok_embed.weight)
    param_ids = {id(p) for p in model.parameters()}
    assert emb_id in param_ids


def test_v0_block_dispatcher_rejects_unknown_axis():
    # All registered kuark options should build; only truly unknown names raise.
    with pytest.raises(ValueError, match="position_kind"):
        _make_model(position_kind="foobar")
    with pytest.raises(ValueError, match="attention_kind"):
        _make_model(attention_kind="quadratic")
    with pytest.raises(ValueError, match="ffn_kind"):
        _make_model(ffn_kind="mixture_of_experts")
    with pytest.raises(ValueError, match="norm_kind"):
        _make_model(norm_kind="layer_norm")
    with pytest.raises(ValueError, match="cross_layer_kind"):
        _make_model(cross_layer_kind="teleport")


def test_v0_cpu_forward_shape_and_dtype():
    """CPU forward in fp32 — shape + dtype regardless of GPU."""
    model = _make_model()
    tokens = torch.randint(0, MODEL.vocab_size, (2, 32), dtype=torch.long)
    logits = model(tokens)
    assert tuple(logits.shape) == (2, 32, MODEL.vocab_size)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


# ---------- GPU tests ----------

@requires_gpu
def test_v0_gpu_fp16_forward_finite():
    model = _make_model().cuda()
    tokens = torch.randint(0, MODEL.vocab_size, (2, 64), dtype=torch.long, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16):
        with torch.no_grad():
            logits = model(tokens)
    assert logits.dtype == torch.float16
    assert torch.isfinite(logits).all()


@requires_gpu
def test_v0_gpu_five_step_train_finite():
    model = _make_model().cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda")

    for _ in range(5):
        tokens = torch.randint(0, MODEL.vocab_size, (2, 65), dtype=torch.long, device="cuda")
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        optim.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
            )
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(gnorm)
        scaler.step(optim)
        scaler.update()
