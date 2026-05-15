"""Faz 10 unit tests — A2/A3/A7 macro-depth + duplication + IdentityBlock."""
from __future__ import annotations

import pytest
import torch

from mind.model.block import Block
from mind.model.masked_block import MaskedBlock
from mind.model.mind_model import MindModel
from mind.mutations.dispatcher import (
    absorb as absorb_mutation,
    apply as apply_mutation,
    enumerate_all_actions,
)
from mind.mutations.duplication import Duplicate, apply_duplicate
from mind.mutations.identity import IdentityBlock
from mind.mutations.macro_depth import (
    MAX_LAYERS,
    MIN_LAYERS,
    DepthAdd,
    DepthRemove,
    apply_depth_add,
    apply_depth_remove,
    enumerate_actions as enumerate_depth,
)


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------


def _make_model(n_layers: int = 4) -> MindModel:
    torch.manual_seed(0)
    return MindModel(
        vocab_size=64, dim=16, n_layers=n_layers, n_heads=2, head_dim=8, ffn_mult=2,
        max_seq_len=64, tied_embeddings=True,
        position_kind="kerple",
    )


# ---------------------------------------------------------------------------
# IdentityBlock
# ---------------------------------------------------------------------------


def test_identity_block_is_pass_through():
    blk = IdentityBlock()
    x = torch.randn(2, 5, 16)
    out = blk(x)
    assert torch.equal(out, x)


def test_identity_block_has_zero_parameters():
    blk = IdentityBlock()
    assert sum(p.numel() for p in blk.parameters()) == 0


def test_identity_block_kuark_config_marker():
    blk = IdentityBlock()
    assert blk.kuark_config["position"] == "identity"


# ---------------------------------------------------------------------------
# DepthAdd
# ---------------------------------------------------------------------------


def test_depth_add_action_name_round_trip():
    a = DepthAdd(after_idx=2)
    assert a.action_name == "depth_add:after=2"
    b = DepthAdd.parse(a.action_name)
    assert b == a


def test_depth_add_parse_rejects_wrong_prefix():
    with pytest.raises(ValueError):
        DepthAdd.parse("depth_remove:layer=0")


def test_apply_depth_add_inserts_masked_block_at_after_plus_one():
    model = _make_model(n_layers=4)
    before_n = len(model.blocks)
    wrapped = apply_depth_add(model, DepthAdd(after_idx=1))
    assert len(model.blocks) == before_n + 1
    assert model.blocks[2] is wrapped
    assert isinstance(wrapped, MaskedBlock)
    assert isinstance(wrapped.base, IdentityBlock)
    assert isinstance(wrapped.new, Block)


def test_apply_depth_add_mask_zero_is_pass_through():
    """At mask=0 the inserted slot must be a no-op (function-preserving)."""
    model = _make_model(n_layers=4)
    model.eval()
    x = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        out_pre = model(x)
    apply_depth_add(model, DepthAdd(after_idx=2))
    # Mask defaults to 0 → MaskedBlock returns base_out (= Identity = x).
    with torch.no_grad():
        out_post = model(x)
    assert torch.allclose(out_pre, out_post)


def test_enumerate_depth_add_blocked_at_max_layers():
    model = _make_model(n_layers=MAX_LAYERS)
    actions = enumerate_depth(model)
    # ADD blocked; REMOVE still legal (n_layers=8 > MIN=2).
    assert not any(isinstance(a, DepthAdd) for a in actions)


# ---------------------------------------------------------------------------
# DepthRemove
# ---------------------------------------------------------------------------


def test_depth_remove_action_name_round_trip():
    a = DepthRemove(layer_idx=1)
    assert a.action_name == "depth_remove:layer=1"
    b = DepthRemove.parse(a.action_name)
    assert b == a


def test_apply_depth_remove_wraps_target_layer():
    model = _make_model(n_layers=4)
    wrapped = apply_depth_remove(model, DepthRemove(layer_idx=2))
    assert model.blocks[2] is wrapped
    assert isinstance(wrapped, MaskedBlock)
    assert isinstance(wrapped.new, IdentityBlock)
    # Length unchanged before absorb.
    assert len(model.blocks) == 4


def test_apply_depth_remove_mask_zero_is_pass_through():
    """At mask=0 the wrapped layer still acts as the original (function-preserving)."""
    model = _make_model(n_layers=4)
    model.eval()
    x = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        out_pre = model(x)
    apply_depth_remove(model, DepthRemove(layer_idx=2))
    with torch.no_grad():
        out_post = model(x)
    assert torch.allclose(out_pre, out_post)


def test_enumerate_depth_remove_blocked_at_min_layers():
    model = _make_model(n_layers=MIN_LAYERS)
    actions = enumerate_depth(model)
    assert not any(isinstance(a, DepthRemove) for a in actions)


# ---------------------------------------------------------------------------
# Duplicate
# ---------------------------------------------------------------------------


def test_duplicate_action_name_round_trip():
    a = Duplicate(src_idx=1)
    assert a.action_name == "dup:layer=1"
    b = Duplicate.parse(a.action_name)
    assert b == a


def test_apply_duplicate_inserts_after_source():
    model = _make_model(n_layers=4)
    wrapped = apply_duplicate(model, Duplicate(src_idx=2))
    assert len(model.blocks) == 5
    assert model.blocks[3] is wrapped
    assert isinstance(wrapped, MaskedBlock)
    assert isinstance(wrapped.base, IdentityBlock)


# ---------------------------------------------------------------------------
# Dispatcher routing — depth/dup
# ---------------------------------------------------------------------------


def test_dispatcher_enumerate_includes_depth_and_dup():
    model = _make_model(n_layers=4)
    pool = enumerate_all_actions(model)
    assert any(a.startswith("depth_add:") for a in pool)
    assert any(a.startswith("depth_remove:") for a in pool)
    assert any(a.startswith("dup:") for a in pool)


def test_dispatcher_apply_routes_depth_add():
    model = _make_model(n_layers=4)
    wrapped = apply_mutation(model, "depth_add:after=1")
    assert len(model.blocks) == 5
    assert isinstance(wrapped, MaskedBlock)


def test_dispatcher_apply_routes_depth_remove():
    model = _make_model(n_layers=4)
    wrapped = apply_mutation(model, "depth_remove:layer=1")
    assert len(model.blocks) == 4   # unchanged before absorb
    assert isinstance(wrapped.new, IdentityBlock)


def test_dispatcher_apply_routes_dup():
    model = _make_model(n_layers=4)
    wrapped = apply_mutation(model, "dup:layer=0")
    assert len(model.blocks) == 5
    assert isinstance(wrapped, MaskedBlock)


# ---------------------------------------------------------------------------
# Absorb semantics — depth_add replaces, depth_remove deletes
# ---------------------------------------------------------------------------


def test_absorb_depth_add_replaces_wrapper_with_new_block():
    model = _make_model(n_layers=4)
    wrapped = apply_mutation(model, "depth_add:after=1")
    assert len(model.blocks) == 5
    absorb_mutation(model, wrapped, "depth_add:after=1")
    assert len(model.blocks) == 5
    # The slot now holds the new Block, not the wrapper.
    assert isinstance(model.blocks[2], Block)
    assert not isinstance(model.blocks[2], MaskedBlock)


def test_absorb_depth_remove_deletes_wrapper():
    model = _make_model(n_layers=4)
    wrapped = apply_mutation(model, "depth_remove:layer=2")
    absorb_mutation(model, wrapped, "depth_remove:layer=2")
    assert len(model.blocks) == 3   # layer removed


def test_absorb_dup_replaces_like_depth_add():
    model = _make_model(n_layers=4)
    wrapped = apply_mutation(model, "dup:layer=2")
    absorb_mutation(model, wrapped, "dup:layer=2")
    assert len(model.blocks) == 5
    # All blocks should be Blocks (no wrapper left).
    for blk in model.blocks:
        assert isinstance(blk, Block)


def test_absorb_atom_swap_replaces_with_new():
    model = _make_model(n_layers=4)
    from mind.mutations.atom_swap import enumerate_actions as enumerate_atom
    target = enumerate_atom(model)[0].action_name
    wrapped = apply_mutation(model, target)
    absorb_mutation(model, wrapped, target)
    assert isinstance(model.blocks[0], Block)
    assert not isinstance(model.blocks[0], MaskedBlock)


# ---------------------------------------------------------------------------
# Snapshot/restore — topology change rollback
# ---------------------------------------------------------------------------


def test_snapshot_restore_after_depth_add():
    """ADD applied → restore() must return to original layer count."""
    from mind.evolution.snapshot import capture, restore
    from mind.training.optimizer import build_optimizer
    model = _make_model(n_layers=4)
    optim = build_optimizer(model)
    snap = capture(model, optim)
    apply_mutation(model, "depth_add:after=1")
    assert len(model.blocks) == 5
    restore(model, optim, snap)
    assert len(model.blocks) == 4
    for blk in model.blocks:
        assert isinstance(blk, Block)
        assert not isinstance(blk, MaskedBlock)


def test_snapshot_restore_after_depth_remove():
    from mind.evolution.snapshot import capture, restore
    from mind.training.optimizer import build_optimizer
    model = _make_model(n_layers=4)
    optim = build_optimizer(model)
    snap = capture(model, optim)
    wrapped = apply_mutation(model, "depth_remove:layer=2")
    absorb_mutation(model, wrapped, "depth_remove:layer=2")
    assert len(model.blocks) == 3
    restore(model, optim, snap)
    assert len(model.blocks) == 4
    for blk in model.blocks:
        assert isinstance(blk, Block)


def test_snapshot_restore_after_dup():
    from mind.evolution.snapshot import capture, restore
    from mind.training.optimizer import build_optimizer
    model = _make_model(n_layers=4)
    optim = build_optimizer(model)
    snap = capture(model, optim)
    apply_mutation(model, "dup:layer=0")
    assert len(model.blocks) == 5
    restore(model, optim, snap)
    assert len(model.blocks) == 4


# ---------------------------------------------------------------------------
# Family parsing
# ---------------------------------------------------------------------------


def test_sampling_family_depth_dup():
    from mind.evolution.sampling import _action_family
    assert _action_family("depth_add:after=1") == "depth_add"
    assert _action_family("depth_remove:layer=2") == "depth_remove"
    assert _action_family("dup:layer=0") == "dup"


def test_tournament_family_depth_dup():
    from mind.evolution.tournament import _action_family
    assert _action_family("depth_add:after=1") == "depth_add"
    assert _action_family("depth_remove:layer=2") == "depth_remove"
    assert _action_family("dup:layer=0") == "dup"


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


def test_apply_depth_add_rejects_at_max():
    model = _make_model(n_layers=MAX_LAYERS)
    with pytest.raises(ValueError):
        apply_depth_add(model, DepthAdd(after_idx=0))


def test_apply_depth_remove_rejects_at_min():
    model = _make_model(n_layers=MIN_LAYERS)
    with pytest.raises(ValueError):
        apply_depth_remove(model, DepthRemove(layer_idx=0))


def test_apply_depth_add_rejects_masked_source():
    model = _make_model(n_layers=4)
    apply_depth_remove(model, DepthRemove(layer_idx=2))
    with pytest.raises(ValueError):
        apply_depth_add(model, DepthAdd(after_idx=2))
