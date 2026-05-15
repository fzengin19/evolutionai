"""Faz 10 unit tests — A6 micro mutations + dispatcher."""
from __future__ import annotations

import pytest
import torch

from mind.model.block import Block
from mind.model.masked_block import MaskedBlock
from mind.model.mind_model import MindModel
from mind.mutations.dispatcher import apply as apply_mutation, enumerate_all_actions
from mind.mutations.micro import (
    MicroMutation,
    apply_micro,
    enumerate_actions as enumerate_micro,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_kerple_model() -> MindModel:
    torch.manual_seed(0)
    return MindModel(
        vocab_size=64, dim=16, n_layers=2, n_heads=2, head_dim=8, ffn_mult=2,
        max_seq_len=64, tied_embeddings=True,
        position_kind="kerple",
    )


def _make_rope_model() -> MindModel:
    torch.manual_seed(0)
    return MindModel(
        vocab_size=64, dim=16, n_layers=2, n_heads=2, head_dim=8, ffn_mult=2,
        max_seq_len=64, tied_embeddings=True,
        position_kind="rope",
    )


# ---------------------------------------------------------------------------
# Action namespace round-trip
# ---------------------------------------------------------------------------


def test_action_name_round_trips():
    a = MicroMutation(layer_idx=2, param="kerple_log_r_init", new_value=-1.0)
    assert a.action_name == "micro:2.kerple_log_r_init.to_-1"
    b = MicroMutation.parse(a.action_name)
    assert b == a


def test_action_name_round_trips_rope():
    a = MicroMutation(layer_idx=0, param="rope_base_freq", new_value=5000.0)
    assert a.action_name == "micro:0.rope_base_freq.to_5000"
    b = MicroMutation.parse(a.action_name)
    assert b == a


def test_parse_rejects_non_micro_action():
    with pytest.raises(ValueError):
        MicroMutation.parse("0.attention.softmax_to_relu2")


def test_parse_rejects_malformed():
    with pytest.raises(ValueError):
        MicroMutation.parse("micro:0.kerple_log_r_init.bad")


# ---------------------------------------------------------------------------
# enumerate_actions — kerple vs rope
# ---------------------------------------------------------------------------


def test_enumerate_kerple_yields_log_r_and_log_p_for_each_layer():
    model = _make_kerple_model()
    acts = enumerate_micro(model)
    # 2 layers × 2 params × 2 values = 8
    assert len(acts) == 8
    layers = {a.layer_idx for a in acts}
    params = {a.param for a in acts}
    values = {a.new_value for a in acts}
    assert layers == {0, 1}
    assert params == {"kerple_log_r_init", "kerple_log_p_init"}
    assert values == {-1.0, 1.0}


def test_enumerate_rope_yields_only_base_freq():
    model = _make_rope_model()
    acts = enumerate_micro(model)
    # 2 layers × 1 param × 2 values = 4
    assert len(acts) == 4
    assert {a.param for a in acts} == {"rope_base_freq"}
    assert {a.new_value for a in acts} == {5000.0, 20000.0}


def test_enumerate_skips_masked_block_layers():
    """A layer already wrapped in MaskedBlock should not be re-enumerated."""
    model = _make_kerple_model()
    base = model.blocks[0]
    # Build a MaskedBlock manually using the same block as both base/new.
    new_blk = Block(
        dim=16, n_heads=2, head_dim=8, ffn_hidden=32, max_seq_len=64,
        position_kind="kerple", attention_kind="softmax",
        ffn_kind="swiglu", norm_kind="pre_rms",
    )
    model.blocks[0] = MaskedBlock(base=base, new=new_blk)
    acts = enumerate_micro(model)
    # Only layer 1 should be enumerated (4 actions).
    assert {a.layer_idx for a in acts} == {1}
    assert len(acts) == 4


# ---------------------------------------------------------------------------
# Near-value filter (added 2026-05-14 after duplicate-winner study)
# ---------------------------------------------------------------------------


def test_enumerate_filters_kerple_log_p_when_already_at_target():
    """If `log_p` on every head is already within tolerance of -1.0, the
    `kerple_log_p_init.to_-1` action is dropped — running it again would just
    overwrite a committed value with a no-op delta."""
    model = _make_kerple_model()
    # Pretend tournament 0 already set log_p on layer 0 to -1.0 (every head).
    model.blocks[0].pos.log_p.data.fill_(-1.0)
    acts = enumerate_micro(model)
    p_actions = [a for a in acts if a.layer_idx == 0 and a.param == "kerple_log_p_init"]
    # to_-1 dropped, to_+1 survives.
    assert {a.new_value for a in p_actions} == {1.0}


def test_enumerate_filters_kerple_log_r_when_already_at_target():
    """Symmetric guarantee for `log_r`."""
    model = _make_kerple_model()
    model.blocks[1].pos.log_r.data.fill_(1.0)
    acts = enumerate_micro(model)
    r_actions = [a for a in acts if a.layer_idx == 1 and a.param == "kerple_log_r_init"]
    assert {a.new_value for a in r_actions} == {-1.0}


def test_enumerate_keeps_action_when_one_head_drifted_off():
    """Max-deviation (not mean): if at least one head is far from target, the
    action stays enumerable — captures asymmetric drift across heads."""
    model = _make_kerple_model()
    # Layer 0 has 2 heads. Set head 0 to -1.0, head 1 to -0.5 (well outside tol).
    model.blocks[0].pos.log_p.data[0] = -1.0
    model.blocks[0].pos.log_p.data[1] = -0.5
    acts = enumerate_micro(model)
    p_actions = [a for a in acts if a.layer_idx == 0 and a.param == "kerple_log_p_init"]
    # to_-1 still listed because head 1 is far from -1.0.
    assert -1.0 in {a.new_value for a in p_actions}


def test_enumerate_filters_within_tolerance_band():
    """Values within `_KERPLE_NEAR_VALUE_TOL` count as 'already there'."""
    from mind.mutations.micro import _KERPLE_NEAR_VALUE_TOL
    model = _make_kerple_model()
    # Drift to just inside the tolerance band — should still be filtered.
    model.blocks[0].pos.log_p.data.fill_(-1.0 + 0.5 * _KERPLE_NEAR_VALUE_TOL)
    acts = enumerate_micro(model)
    p_actions = [a for a in acts if a.layer_idx == 0 and a.param == "kerple_log_p_init"]
    assert -1.0 not in {a.new_value for a in p_actions}


def test_enumerate_keeps_action_when_drift_exceeds_tolerance():
    """Drift larger than tolerance brings the action back into the pool —
    micro mutation becomes a real 'snap back to canonical' option again."""
    from mind.mutations.micro import _KERPLE_NEAR_VALUE_TOL
    model = _make_kerple_model()
    # Drift well past the tolerance band.
    model.blocks[0].pos.log_p.data.fill_(-1.0 + 2.0 * _KERPLE_NEAR_VALUE_TOL)
    acts = enumerate_micro(model)
    p_actions = [a for a in acts if a.layer_idx == 0 and a.param == "kerple_log_p_init"]
    assert -1.0 in {a.new_value for a in p_actions}


# ---------------------------------------------------------------------------
# apply_micro — kerple
# ---------------------------------------------------------------------------


def test_apply_kerple_log_r_overrides_param_in_new_branch():
    model = _make_kerple_model()
    # Warm log_r to a known value so we can verify the override.
    model.blocks[0].pos.log_r.data.fill_(0.42)
    action = MicroMutation(0, "kerple_log_r_init", -1.0)
    wrapped = apply_micro(model, action)
    assert isinstance(wrapped, MaskedBlock)
    assert torch.allclose(
        wrapped.new.pos.log_r, torch.full_like(wrapped.new.pos.log_r, -1.0)
    )
    # Base is untouched.
    assert torch.allclose(
        wrapped.base.pos.log_r, torch.full_like(wrapped.base.pos.log_r, 0.42)
    )


def test_apply_kerple_log_p_overrides_param():
    model = _make_kerple_model()
    action = MicroMutation(1, "kerple_log_p_init", 1.0)
    wrapped = apply_micro(model, action)
    assert torch.allclose(
        wrapped.new.pos.log_p, torch.full_like(wrapped.new.pos.log_p, 1.0)
    )


def test_apply_micro_starts_at_mask_zero_byte_exact_to_base():
    """Master plan MSG zırh contract: mask=0 ⇒ output byte-equals base output."""
    model = _make_kerple_model()
    model.eval()
    x = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        out_pre = model(x)
    action = MicroMutation(0, "kerple_log_r_init", -1.0)
    wrapped = apply_micro(model, action)
    wrapped.set_mask(0.0)
    with torch.no_grad():
        out_post = model(x)
    # mask=0 ⇒ identical forward.
    assert torch.allclose(out_pre, out_post)


# ---------------------------------------------------------------------------
# apply_micro — rope
# ---------------------------------------------------------------------------


def test_apply_rope_base_freq_rebuilds_tables():
    model = _make_rope_model()
    cos_before = model.blocks[0].pos.cos_cache.clone()
    action = MicroMutation(0, "rope_base_freq", 5000.0)
    wrapped = apply_micro(model, action)
    cos_after = wrapped.new.pos.cos_cache
    # Same shape, different content.
    assert cos_after.shape == cos_before.shape
    assert not torch.allclose(cos_after, cos_before)


# ---------------------------------------------------------------------------
# apply_micro — guards
# ---------------------------------------------------------------------------


def test_apply_micro_rejects_mismatched_position_kind():
    model = _make_kerple_model()
    # rope micro on a kerple layer
    bad = MicroMutation(0, "rope_base_freq", 5000.0)
    with pytest.raises(ValueError):
        apply_micro(model, bad)


def test_apply_micro_rejects_already_wrapped_layer():
    model = _make_kerple_model()
    apply_micro(model, MicroMutation(0, "kerple_log_r_init", -1.0))
    with pytest.raises(ValueError):
        apply_micro(model, MicroMutation(0, "kerple_log_p_init", 1.0))


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def test_dispatcher_enumerate_includes_both_atom_and_micro():
    """enumerate_all_actions includes atom_swap (bare) AND micro (prefixed).
    Faz 10 also adds depth_add/depth_remove/dup; we only assert atom + micro
    are present here (the macro_depth test exercises the rest)."""
    model = _make_kerple_model()
    pool = enumerate_all_actions(model)
    atom_names = [a for a in pool if ":" not in a]
    micro_names = [a for a in pool if a.startswith("micro:")]
    assert len(atom_names) > 0
    assert len(micro_names) == 8     # 2 layers × 4 kerple actions


def test_dispatcher_apply_routes_micro_to_apply_micro():
    model = _make_kerple_model()
    wrapped = apply_mutation(model, "micro:0.kerple_log_r_init.to_-1")
    assert isinstance(wrapped, MaskedBlock)
    assert torch.allclose(
        wrapped.new.pos.log_r, torch.full_like(wrapped.new.pos.log_r, -1.0)
    )


def test_dispatcher_apply_routes_atom_swap_for_bare_name():
    model = _make_kerple_model()
    # First find any valid atom-swap action against this model.
    from mind.mutations.atom_swap import enumerate_actions as enumerate_atom
    atom_actions = enumerate_atom(model)
    target = atom_actions[0].action_name   # bare
    wrapped = apply_mutation(model, target)
    assert isinstance(wrapped, MaskedBlock)


def test_dispatcher_apply_routes_atom_swap_with_explicit_atom_prefix():
    model = _make_kerple_model()
    from mind.mutations.atom_swap import enumerate_actions as enumerate_atom
    atom_actions = enumerate_atom(model)
    target = f"atom:{atom_actions[0].action_name}"
    wrapped = apply_mutation(model, target)
    assert isinstance(wrapped, MaskedBlock)


def test_dispatcher_rejects_unknown_prefix():
    model = _make_kerple_model()
    with pytest.raises(ValueError):
        apply_mutation(model, "unknown:0.foo.to_bar")


# ---------------------------------------------------------------------------
# Family parsing (sampler + tournament anti-stagnation)
# ---------------------------------------------------------------------------


def test_sampling_action_family_micro():
    from mind.evolution.sampling import _action_family
    assert _action_family("micro:0.kerple_log_r_init.to_-1") == "micro.kerple_log_r_init"
    assert _action_family("micro:2.rope_base_freq.to_20000") == "micro.rope_base_freq"


def test_sampling_action_family_atom_bare_and_prefixed():
    from mind.evolution.sampling import _action_family
    assert _action_family("0.attention.softmax_to_relu2") == "attention.relu2"
    assert _action_family("atom:0.attention.softmax_to_relu2") == "attention.relu2"


def test_tournament_action_family_micro():
    from mind.evolution.tournament import _action_family
    assert _action_family("micro:0.kerple_log_r_init.to_-1") == "micro.kerple_log_r_init"
    assert _action_family(None) is None
    assert _action_family("atom:1.ffn.swiglu_to_geglu") == "ffn.geglu"
