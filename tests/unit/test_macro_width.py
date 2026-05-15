"""Faz 12 — macro_width unit tests.

Coverage:
  - Action namespace round-trip (parse ↔ action_name).
  - enumerate_actions: step size, cap, skips wrapped layers.
  - widen_ffn_in_place: function-preserving (Net2WiderNet) on all four FFN
    variants (swiglu, geglu, vanilla, relu2_ffn) at fp32 — tight tolerance.
  - apply_width_grow: builds MaskedBlock(base, new) where new(x) == base(x)
    in fp32, mask=0 byte-exact preserved.
  - dispatcher routing: width: prefix lands in apply_width_grow.
  - family parser: width:1.ffn.h384_to_h512 → family `width.ffn`.
"""
from __future__ import annotations

import torch

from mind.evolution.sampling import _action_family as sampling_family
from mind.evolution.tournament import _action_family as tournament_family
from mind.mutations.dispatcher import apply as apply_mutation, enumerate_all_actions
from mind.mutations.macro_width import (
    MAX_FFN_HIDDEN,
    WIDTH_STEP,
    WidthGrow,
    apply_width_grow,
    enumerate_actions,
    widen_ffn_in_place,
)
from mind.model.block import Block
from mind.model.ffn.geglu import GeGLU
from mind.model.ffn.relu2_ffn import ReLU2FFN
from mind.model.ffn.swiglu import SwiGLU
from mind.model.ffn.vanilla import VanillaMLP
from mind.model.masked_block import MaskedBlock
from mind.model.mind_model import MindModel


# ---------------------------------------------------------------------------
# Action namespace
# ---------------------------------------------------------------------------


def test_widthgrow_action_name_roundtrip():
    action = WidthGrow(layer_idx=1, axis="ffn", old_hidden=384, new_hidden=512)
    assert action.action_name == "width:1.ffn.h384_to_h512"
    parsed = WidthGrow.parse(action.action_name)
    assert parsed == action


def test_widthgrow_parse_rejects_non_width():
    import pytest
    with pytest.raises(ValueError):
        WidthGrow.parse("0.ffn.swiglu_to_vanilla")
    with pytest.raises(ValueError):
        WidthGrow.parse("width:1.ffn.bad")


# ---------------------------------------------------------------------------
# enumerate_actions
# ---------------------------------------------------------------------------


def _tiny_model(ffn_hidden: int = 24, n_layers: int = 3) -> MindModel:
    """Small model with custom ffn_hidden — keep tests fast."""
    torch.manual_seed(0)
    # ffn_mult is computed internally as ffn_hidden / dim; pass dim+hidden
    # explicitly via the MindModel ctor.
    return MindModel(
        vocab_size=64, dim=8, n_layers=n_layers, n_heads=2, head_dim=4,
        ffn_mult=ffn_hidden // 8,    # MindModel takes ffn_mult; hidden = dim*mult
        max_seq_len=16, tied_embeddings=True, position_kind="kerple",
    )


def test_enumerate_yields_one_action_per_block_when_under_cap():
    model = _tiny_model(ffn_hidden=24, n_layers=3)
    # MAX_FFN_HIDDEN=768 is *much* larger than 24+128, so every layer qualifies.
    actions = enumerate_actions(model)
    assert len(actions) == 3
    assert all(a.axis == "ffn" for a in actions)
    assert all(a.new_hidden == a.old_hidden + WIDTH_STEP for a in actions)


def test_enumerate_skips_wrapped_layers():
    """MaskedBlock isn't a Block → enumerate filters it out so we don't stack
    two width mutations on the same layer mid-probe."""
    model = _tiny_model(n_layers=3)
    # Wrap layer 1 with a fake MaskedBlock to simulate a mid-probe state.
    model.blocks[1] = MaskedBlock(base=model.blocks[1], new=model.blocks[1])
    actions = enumerate_actions(model)
    assert {a.layer_idx for a in actions} == {0, 2}


def test_enumerate_empty_when_all_layers_at_cap():
    """Construct a model whose ffn_hidden is already at MAX so no growth step
    fits under the cap."""
    torch.manual_seed(0)
    # ffn_mult = MAX/dim = 768/8 = 96. So ffn_hidden = 768 at every layer.
    model = MindModel(
        vocab_size=64, dim=8, n_layers=2, n_heads=2, head_dim=4,
        ffn_mult=MAX_FFN_HIDDEN // 8,
        max_seq_len=16, tied_embeddings=True, position_kind="kerple",
    )
    assert enumerate_actions(model) == []


def test_dispatcher_enumerate_includes_width():
    model = _tiny_model()
    actions = enumerate_all_actions(model)
    assert any(a.startswith("width:") for a in actions)


# ---------------------------------------------------------------------------
# Net2WiderNet function-preservation per FFN variant
# ---------------------------------------------------------------------------


def _function_preserves(old_ffn, new_ffn_cls, dim, old_h, new_h, *, seed=42, atol=1e-5):
    """Helper: build new_ffn, widen from old_ffn, assert outputs match."""
    torch.manual_seed(0)
    new_ffn = new_ffn_cls(dim, new_h)
    widen_ffn_in_place(old_ffn, new_ffn, seed=seed)
    x = torch.randn(2, 4, dim)
    with torch.no_grad():
        out_old = old_ffn(x)
        out_new = new_ffn(x)
    diff = (out_new - out_old).abs().max().item()
    assert diff < atol, f"function-preservation broken: max diff {diff}"


def test_widen_swiglu_is_function_preserving_fp32():
    torch.manual_seed(7)
    dim, old_h, new_h = 16, 32, 48
    old_ffn = SwiGLU(dim, old_h)
    _function_preserves(old_ffn, SwiGLU, dim, old_h, new_h, atol=1e-5)


def test_widen_geglu_is_function_preserving_fp32():
    torch.manual_seed(8)
    dim, old_h, new_h = 16, 32, 48
    old_ffn = GeGLU(dim, old_h)
    _function_preserves(old_ffn, GeGLU, dim, old_h, new_h, atol=1e-5)


def test_widen_vanilla_is_function_preserving_fp32():
    torch.manual_seed(9)
    dim, old_h, new_h = 16, 32, 48
    old_ffn = VanillaMLP(dim, old_h)
    _function_preserves(old_ffn, VanillaMLP, dim, old_h, new_h, atol=1e-5)


def test_widen_relu2_is_function_preserving_fp32():
    torch.manual_seed(10)
    dim, old_h, new_h = 16, 32, 48
    old_ffn = ReLU2FFN(dim, old_h)
    _function_preserves(old_ffn, ReLU2FFN, dim, old_h, new_h, atol=1e-5)


def test_widen_rejects_non_growing_new_h():
    import pytest
    torch.manual_seed(0)
    a = SwiGLU(16, 32)
    b = SwiGLU(16, 32)
    with pytest.raises(ValueError):
        widen_ffn_in_place(a, b, seed=0)


def test_widen_rejects_class_mismatch_on_gate():
    """SwiGLU has gate_proj, VanillaMLP doesn't — widening across classes is
    a contract violation we'd rather surface than silently mis-init."""
    import pytest
    torch.manual_seed(0)
    a = SwiGLU(16, 32)
    b_no_gate = VanillaMLP(16, 48)
    with pytest.raises(TypeError):
        widen_ffn_in_place(a, b_no_gate, seed=0)


# ---------------------------------------------------------------------------
# apply_width_grow — full block-level function preservation
# ---------------------------------------------------------------------------


def test_apply_width_grow_wraps_layer_in_maskedblock():
    model = _tiny_model(n_layers=3)
    actions = enumerate_actions(model)
    target = next(a for a in actions if a.layer_idx == 1)

    wrapped = apply_width_grow(model, target)
    assert isinstance(wrapped, MaskedBlock)
    assert model.blocks[1] is wrapped
    # MaskedBlock.new has the wider FFN.
    new_block = wrapped.new
    assert isinstance(new_block, Block)
    # ffn_hidden is read off the live weight matrix.
    assert new_block.strategy.ffn.up_proj.weight.shape[0] == target.new_hidden


def test_apply_width_grow_mask_0_is_byte_exact():
    """With mask=0 the wrapper returns the base block's output unchanged."""
    model = _tiny_model(n_layers=3)
    x = torch.randint(0, 64, (1, 4))
    model.eval()
    with torch.no_grad():
        pre = model(x)
    actions = enumerate_actions(model)
    wrapped = apply_width_grow(model, actions[0])
    assert float(wrapped.mask.item()) == 0.0
    with torch.no_grad():
        post = model(x)
    assert torch.equal(pre, post)   # byte-exact at mask=0


def test_apply_width_grow_mask_1_is_function_preserving_fp32():
    """Net2WiderNet's guarantee: at mask=1 the wider branch's output matches
    the base in fp32 to small tolerance."""
    torch.manual_seed(11)
    model = _tiny_model(n_layers=3)
    x = torch.randint(0, 64, (1, 4))
    model.eval()
    with torch.no_grad():
        pre = model(x)
    actions = enumerate_actions(model)
    wrapped = apply_width_grow(model, actions[1])
    wrapped.set_mask(1.0)
    with torch.no_grad():
        post = model(x)
    # fp32 throughout the test model; tolerance accounts for accumulation in
    # the larger gathered/divided down_proj.
    diff = (post - pre).abs().max().item()
    assert diff < 1e-4, f"function-preservation broken at mask=1: max diff {diff}"


def test_apply_width_grow_rejects_already_wrapped():
    import pytest
    model = _tiny_model(n_layers=3)
    actions = enumerate_actions(model)
    apply_width_grow(model, actions[0])
    # Trying to apply another width grow to the same wrapped layer fails.
    with pytest.raises(ValueError):
        apply_width_grow(
            model,
            WidthGrow(layer_idx=0, axis="ffn",
                      old_hidden=actions[0].old_hidden, new_hidden=actions[0].new_hidden),
        )


def test_apply_width_grow_old_hidden_mismatch_raises():
    import pytest
    model = _tiny_model(n_layers=3)
    bogus = WidthGrow(layer_idx=0, axis="ffn", old_hidden=999, new_hidden=1024)
    with pytest.raises(ValueError):
        apply_width_grow(model, bogus)


def test_apply_width_grow_rejects_non_ffn_axis():
    import pytest
    model = _tiny_model(n_layers=3)
    bogus = WidthGrow(layer_idx=0, axis="n_heads", old_hidden=24, new_hidden=152)
    with pytest.raises(NotImplementedError):
        apply_width_grow(model, bogus)


# ---------------------------------------------------------------------------
# Dispatcher + family parser
# ---------------------------------------------------------------------------


def test_dispatcher_routes_width_prefix_to_apply_width_grow():
    model = _tiny_model(n_layers=3)
    actions = [a for a in enumerate_all_actions(model) if a.startswith("width:")]
    assert actions
    wrapped = apply_mutation(model, actions[0])
    assert isinstance(wrapped, MaskedBlock)


def test_action_family_width_in_sampling():
    assert sampling_family("width:0.ffn.h384_to_h512") == "width.ffn"


def test_action_family_width_in_tournament():
    assert tournament_family("width:1.ffn.h384_to_h512") == "width.ffn"
