"""Adım C — warm-init smart-init tests.

`warm_init` copies shape-compatible params from base block into new block,
giving the mutation a non-random starting point. These tests verify:

  1. mask=0 byte-exact preservation still holds (warm_init only touches new).
  2. warm_init copies expected params for each axis swap.
  3. warm_init leaves new-only params (e.g. differential's lambda_param) random.
  4. mask=1 outputs are closer to base than a random-init equivalent would be.
  5. DeepNorm beta-scaling is preserved through warm_init.
"""
from __future__ import annotations

import torch

from mind.config import MODEL
from mind.model.block import Block
from mind.model.masked_block import MaskedBlock
from mind.model.mind_model import MindModel
from mind.model.norm.deep import DeepNormStrategy
from mind.mutations.atom_swap import AtomSwap, apply_atom_swap
from mind.mutations.warm_init import warm_init


SEED = 12345


def _make_v0_model() -> MindModel:
    torch.manual_seed(SEED)
    return MindModel(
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


def _byte_exact_input(model: MindModel) -> torch.Tensor:
    torch.manual_seed(SEED + 1)
    tokens = torch.randint(0, MODEL.vocab_size, (2, 32), dtype=torch.long)
    return model.tok_embed(tokens)


# ---------------------------------------------------------------------------
# 1. mask=0 byte-exact still holds after warm_init
# ---------------------------------------------------------------------------


def test_warm_init_preserves_mask0_byte_exact():
    """Sanity check that the MSG zırhı still holds — warm_init only touches `new`."""
    model = _make_v0_model()
    x = _byte_exact_input(model)
    base_block = model.blocks[0]
    expected = base_block(x).detach().clone()

    wrapped = apply_atom_swap(
        model, AtomSwap(0, "attention", "softmax", "relu2")
    )
    assert isinstance(wrapped, MaskedBlock)
    assert float(wrapped.mask.item()) == 0.0
    assert torch.equal(wrapped(x).detach(), expected)


# ---------------------------------------------------------------------------
# 2. Copy behavior per axis
# ---------------------------------------------------------------------------


def test_warm_init_attention_swap_copies_qkvo_and_ffn():
    """softmax→relu2 keeps q/k/v/o + ffn + norm; new branch starts non-random."""
    model = _make_v0_model()
    wrapped = apply_atom_swap(
        model, AtomSwap(0, "attention", "softmax", "relu2")
    )
    base = wrapped.base
    new = wrapped.new

    # All four attention projections must match byte-exact post-copy.
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        b = getattr(base.strategy.attn, name).weight
        n = getattr(new.strategy.attn, name).weight
        assert torch.equal(b, n), f"attn.{name} not copied"

    # FFN (untouched axis) must also match.
    for name in ("gate_proj", "up_proj", "down_proj"):
        b = getattr(base.strategy.ffn, name).weight
        n = getattr(new.strategy.ffn, name).weight
        assert torch.equal(b, n), f"ffn.{name} not copied"


def test_warm_init_ffn_swap_copies_overlapping_projections():
    """swiglu→vanilla: up_proj + down_proj copied, gate_proj is new-only."""
    model = _make_v0_model()
    wrapped = apply_atom_swap(
        model, AtomSwap(0, "ffn", "swiglu", "vanilla")
    )
    base = wrapped.base
    new = wrapped.new

    # up_proj and down_proj exist in both — must be byte-equal.
    assert torch.equal(base.strategy.ffn.up_proj.weight, new.strategy.ffn.up_proj.weight)
    assert torch.equal(base.strategy.ffn.down_proj.weight, new.strategy.ffn.down_proj.weight)

    # gate_proj exists only in base — new (vanilla) doesn't have it.
    assert not hasattr(new.strategy.ffn, "gate_proj")


def test_warm_init_norm_swap_copies_attn_ffn_and_compatible_norms():
    """pre_rms→post_rms: norm_attn/norm_ffn path matches in both → copied."""
    model = _make_v0_model()
    wrapped = apply_atom_swap(
        model, AtomSwap(0, "norm", "pre_rms", "post_rms")
    )
    base = wrapped.base
    new = wrapped.new

    # attn/ffn are the same axes — copied through.
    assert torch.equal(base.strategy.attn.q_proj.weight, new.strategy.attn.q_proj.weight)
    assert torch.equal(base.strategy.ffn.up_proj.weight, new.strategy.ffn.up_proj.weight)

    # Both pre_rms and post_rms use norm_attn/norm_ffn — same path, copied.
    assert torch.equal(base.strategy.norm_attn.weight, new.strategy.norm_attn.weight)
    assert torch.equal(base.strategy.norm_ffn.weight, new.strategy.norm_ffn.weight)


def test_warm_init_norm_swap_to_sandwich_copies_attn_ffn_only():
    """pre_rms→sandwich: norm path differs (norm_attn vs pre_attn/post_attn)."""
    model = _make_v0_model()
    wrapped = apply_atom_swap(
        model, AtomSwap(0, "norm", "pre_rms", "sandwich")
    )
    base = wrapped.base
    new = wrapped.new

    # attn/ffn still copy through — common path.
    assert torch.equal(base.strategy.attn.q_proj.weight, new.strategy.attn.q_proj.weight)
    assert torch.equal(base.strategy.ffn.up_proj.weight, new.strategy.ffn.up_proj.weight)

    # Sandwich's pre_attn/post_attn paths don't exist in base → left at random init.
    assert hasattr(new.strategy, "pre_attn")
    # We can't byte-compare against missing base, but we can confirm it's a sane tensor.
    assert torch.isfinite(new.strategy.pre_attn.weight).all()


def test_warm_init_position_swap_copies_attn_ffn_norm():
    """kerple→rope: only the position submodule differs."""
    model = _make_v0_model()
    wrapped = apply_atom_swap(
        model, AtomSwap(0, "position", "kerple", "rope")
    )
    base = wrapped.base
    new = wrapped.new

    # Whole transformer body should be byte-equal — position-only swap.
    assert torch.equal(base.strategy.attn.q_proj.weight, new.strategy.attn.q_proj.weight)
    assert torch.equal(base.strategy.ffn.down_proj.weight, new.strategy.ffn.down_proj.weight)
    assert torch.equal(base.strategy.norm_attn.weight, new.strategy.norm_attn.weight)


# ---------------------------------------------------------------------------
# 3. New-only params stay random (don't crash)
# ---------------------------------------------------------------------------


def test_warm_init_leaves_differential_lambda_param_alone():
    """softmax→differential: differential has a `lambda_param` not in softmax."""
    model = _make_v0_model()
    wrapped = apply_atom_swap(
        model, AtomSwap(0, "attention", "softmax", "differential")
    )
    new = wrapped.new
    # lambda_param exists on the new attention only.
    assert hasattr(new.strategy.attn, "lambda_param")
    # Init value is 0.8 (per differential.py) — warm_init shouldn't have changed it.
    assert torch.allclose(
        new.strategy.attn.lambda_param,
        torch.full_like(new.strategy.attn.lambda_param, 0.8),
    )


# ---------------------------------------------------------------------------
# 4. Warm-initialized new is closer to base output than a random equivalent
# ---------------------------------------------------------------------------


def test_warm_init_makes_mask1_output_closer_to_base_than_random():
    """Functional test — at mask=1, warm_init's new output is closer to base
    output than a freshly-initialized block would be. Same swap, two runs:
    once with warm_init, once where we re-randomize new after warm_init."""
    model_a = _make_v0_model()
    model_b = _make_v0_model()
    x_a = _byte_exact_input(model_a)
    x_b = _byte_exact_input(model_b)

    base_out_a = model_a.blocks[0](x_a).detach().clone()
    base_out_b = model_b.blocks[0](x_b).detach().clone()
    assert torch.equal(base_out_a, base_out_b)

    swap = AtomSwap(0, "attention", "softmax", "relu2")
    wrapped_warm = apply_atom_swap(model_a, swap)
    wrapped_rand = apply_atom_swap(model_b, swap)

    # Overwrite wrapped_rand.new with re-randomized weights so warm_init is
    # effectively undone for this control sample.
    torch.manual_seed(SEED + 99)
    for p in wrapped_rand.new.parameters():
        if p.dim() >= 2:
            torch.nn.init.normal_(p, mean=0.0, std=0.02)

    wrapped_warm.set_mask(1.0)
    wrapped_rand.set_mask(1.0)
    out_warm = wrapped_warm(x_a).detach()
    out_rand = wrapped_rand(x_b).detach()

    dist_warm = (out_warm - base_out_a).abs().mean().item()
    dist_rand = (out_rand - base_out_b).abs().mean().item()
    # Warm-init should yield outputs noticeably closer to base than random
    # (we're testing this is true on average, not byte-exact).
    assert dist_warm < dist_rand, (
        f"warm_init didn't help: dist_warm={dist_warm:.4f} dist_rand={dist_rand:.4f}"
    )


# ---------------------------------------------------------------------------
# 5. DeepNorm beta-scaling preserved through warm_init
# ---------------------------------------------------------------------------


def test_warm_init_preserves_deepnorm_beta_scaling():
    """pre_rms→deep: after warm_init, attn/ffn weights must equal base × beta.

    DeepNorm's __init__ multiplies all attn/ffn Linear weights by self.beta.
    A generic name-copy from a pre_rms base (no beta) would overwrite this.
    The warm_init hook must re-apply beta so the deep strategy's init contract
    holds.
    """
    model = _make_v0_model()
    wrapped = apply_atom_swap(
        model, AtomSwap(0, "norm", "pre_rms", "deep")
    )
    new = wrapped.new
    base = wrapped.base
    assert isinstance(new.strategy, DeepNormStrategy)
    beta = float(new.strategy.beta)

    # Pick one Linear from attn and one from ffn; both must equal base × beta.
    expected_q = base.strategy.attn.q_proj.weight * beta
    actual_q = new.strategy.attn.q_proj.weight
    assert torch.allclose(actual_q, expected_q, atol=1e-6), (
        "DeepNorm beta-scaling lost on attn.q_proj after warm_init"
    )

    expected_up = base.strategy.ffn.up_proj.weight * beta
    actual_up = new.strategy.ffn.up_proj.weight
    assert torch.allclose(actual_up, expected_up, atol=1e-6), (
        "DeepNorm beta-scaling lost on ffn.up_proj after warm_init"
    )


# ---------------------------------------------------------------------------
# 6. Direct unit test of warm_init function (no atom_swap dispatcher)
# ---------------------------------------------------------------------------


def test_warm_init_function_report_lists_copied_paths():
    """Direct call to warm_init returns a WarmInitReport with copied paths."""
    torch.manual_seed(SEED)
    base = Block(
        dim=32, n_heads=2, head_dim=16, ffn_hidden=64, max_seq_len=16,
        position_kind="kerple", attention_kind="softmax",
        ffn_kind="swiglu", norm_kind="pre_rms",
    )
    torch.manual_seed(SEED + 1)
    new = Block(
        dim=32, n_heads=2, head_dim=16, ffn_hidden=64, max_seq_len=16,
        position_kind="kerple", attention_kind="relu2",   # swapped axis
        ffn_kind="swiglu", norm_kind="pre_rms",
    )

    report = warm_init(base, new)
    # We expect q/k/v/o + ffn projections + norm_attn/norm_ffn copied.
    assert any("strategy.attn.q_proj.weight" in c for c in report.copied)
    assert any("strategy.ffn.gate_proj.weight" in c for c in report.copied)
    assert any("strategy.norm_attn.weight" in c for c in report.copied)
    # No shape mismatches expected for this swap.
    assert report.skipped_shape == []
    # No DeepNorm hook needed (pre_rms target).
    assert report.post_hook is None
