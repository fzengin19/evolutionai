"""Faz 4 unit tests — MSG zırhı + atom-swap dispatcher.

Master plan §17 Faz 4 exit criteria:
  - "MSG mask=0 byte-exact preservation 16 test geçti."
  - "mask=0 → 1 ramp formülü doğru (ratio × probe_steps, default 0.3)."
  - "16 atom-swap aksiyonu dispatcher'dan çalışıyor."

For the byte-exact tests we build a V0-uniform model, swap one axis on
layer 0 to each of the 12 NON-V0 options, set mask=0, and assert the
wrapped block's output is bit-identical to the base block's output. With
mask=0, `(1 - 0) * base + 0 * new == base` exactly in IEEE 754.

We test 12 mask=0 swaps (4 swap targets minus the V0 default per axis ×
not testing `latent` since it raises). Plus 4 sanity tests covering the
ramp formula and dispatcher contract.
"""
from __future__ import annotations

import pytest
import torch

from mind.config import MODEL
from mind.model.block import Block
from mind.model.masked_block import MaskedBlock, msg_ramp_steps
from mind.model.mind_model import MindModel
from mind.mutations.atom_swap import (
    AtomSwap,
    apply_atom_swap,
    enumerate_actions,
)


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
    """Same activations every call so byte-exact assertions are reproducible."""
    torch.manual_seed(SEED + 1)
    tokens = torch.randint(0, MODEL.vocab_size, (2, 32), dtype=torch.long)
    return model.tok_embed(tokens)


# 12 swaps that don't hit the `latent` stub. V0 defaults: kerple/softmax/swiglu/pre_rms.
PRESERVATION_CASES = [
    # position axis: 2 swaps (kerple→rope, kerple→nope; skip latent)
    ("position", "kerple", "rope"),
    ("position", "kerple", "nope"),
    # attention axis: 3 swaps
    ("attention", "softmax", "relu2"),
    ("attention", "softmax", "differential"),
    ("attention", "softmax", "sigmoid"),
    # ffn axis: 3 swaps
    ("ffn", "swiglu", "geglu"),
    ("ffn", "swiglu", "vanilla"),
    ("ffn", "swiglu", "relu2_ffn"),
    # norm axis: 3 swaps
    ("norm", "pre_rms", "post_rms"),
    ("norm", "pre_rms", "sandwich"),
    ("norm", "pre_rms", "deep"),
]


@pytest.mark.parametrize("axis,old,new", PRESERVATION_CASES)
def test_msg_mask0_byte_exact(axis, old, new):
    """At mask=0, the wrapped block must produce identical output to the base."""
    model = _make_v0_model()
    x = _byte_exact_input(model)

    base_block = model.blocks[0]
    expected = base_block(x).detach().clone()

    action = AtomSwap(layer_idx=0, axis=axis, old_option=old, new_option=new)
    wrapped = apply_atom_swap(model, action)
    assert isinstance(wrapped, MaskedBlock)
    assert float(wrapped.mask.item()) == 0.0

    actual = wrapped(x).detach()
    # Byte-exact: same shape, same dtype, every element identical.
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected), (
        f"axis={axis} swap {old}→{new} broke byte-exact preservation "
        f"(max abs diff={(actual - expected).abs().max().item():.2e})"
    )


def test_msg_ramp_formula_matches_master_plan():
    # Default ratio 0.3: ramp = 0.3 × probe_steps, clamped to ≥1.
    assert msg_ramp_steps(50) == 15
    assert msg_ramp_steps(100) == 30
    assert msg_ramp_steps(600) == 180   # V0 preset
    assert msg_ramp_steps(1) == 1       # clamped to ≥1


def test_msg_ramp_ratio_override():
    # Caller may pass a different ratio (e.g. legacy 0.6 or aggressive 0.1).
    assert msg_ramp_steps(100, ratio=0.6) == 60
    assert msg_ramp_steps(100, ratio=0.1) == 10
    assert msg_ramp_steps(100, ratio=0.5) == 50


def test_msg_ramp_advances_to_one():
    model = _make_v0_model()
    wrapped = apply_atom_swap(
        model, AtomSwap(0, "attention", "softmax", "relu2")
    )
    ramp = msg_ramp_steps(50)  # 15 steps with default ratio
    for _ in range(ramp):
        wrapped.step_mask(ramp)
    assert float(wrapped.mask.item()) == pytest.approx(1.0, abs=1e-6)


def test_msg_mask1_uses_new_branch_only():
    model = _make_v0_model()
    x = _byte_exact_input(model)
    base_out = model.blocks[0](x).detach().clone()

    wrapped = apply_atom_swap(
        model, AtomSwap(0, "ffn", "swiglu", "vanilla")
    )
    wrapped.set_mask(1.0)
    out_at_1 = wrapped(x).detach()
    # At mask=1, output should equal *only* the new branch — generally
    # different from the base output (no guarantee of approximation).
    assert not torch.allclose(out_at_1, base_out, atol=1e-3)


def test_enumerate_actions_count_matches_master_plan_at_launch():
    """At V0 we have 4 layers × 4 axes × 3 swaps = 48 raw, minus the `latent`
    position stub (1 per layer = 4) → 44 actually-buildable atom-swap actions.

    `latent` is an axis option that exists in the registry but raises
    NotImplementedError on construction (MLA-lite — Faz 11+ scope). Skipping
    it here keeps the sampler from wasting tournament slots on dead options.
    """
    model = _make_v0_model()
    actions = enumerate_actions(model)
    assert len(actions) == 44, f"expected 44 buildable atom-swaps at V0, got {len(actions)}"
    # All four non-cross-layer axes still appear.
    axes_seen = {a.axis for a in actions}
    assert axes_seen == {"position", "attention", "ffn", "norm"}
    # No latent swap should leak through.
    assert not any(a.new_option == "latent" for a in actions)


def test_apply_atom_swap_rejects_double_wrap():
    model = _make_v0_model()
    apply_atom_swap(model, AtomSwap(0, "attention", "softmax", "relu2"))
    with pytest.raises(ValueError, match="already wrapped"):
        apply_atom_swap(model, AtomSwap(0, "ffn", "swiglu", "geglu"))


def test_apply_atom_swap_rejects_mismatched_old_option():
    model = _make_v0_model()
    with pytest.raises(ValueError, match="mismatch"):
        # V0 has softmax, not relu2 — old_option=relu2 is wrong.
        apply_atom_swap(model, AtomSwap(0, "attention", "relu2", "sigmoid"))


def test_atom_swap_action_name_round_trip():
    a = AtomSwap(layer_idx=2, axis="ffn", old_option="swiglu", new_option="geglu")
    name = a.action_name
    assert name == "2.ffn.swiglu_to_geglu"
    assert AtomSwap.parse(name) == a
