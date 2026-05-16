"""TopologyMutation, dispatcher, and snapshot interaction tests."""
from __future__ import annotations

import pytest
import torch

from mind.model.cross_layer import (
    HyperConnection,
    MultiSkip,
    NoCrossConnection,
    SingleSkip,
)
from mind.model.masked_cross import MaskedCross
from mind.model.mind_model import MindModel
from mind.mutations.dispatcher import (
    absorb as absorb_mutation,
    apply as apply_mutation,
    enumerate_all_actions,
)
from mind.mutations.topology import (
    TopologyMutation,
    apply_topology,
    enumerate_actions as enumerate_topology,
)


def _make_model(n_layers: int = 4) -> MindModel:
    torch.manual_seed(0)
    return MindModel(
        vocab_size=64, dim=16, n_layers=n_layers, n_heads=2, head_dim=8, ffn_mult=2,
        max_seq_len=64, tied_embeddings=True, position_kind="kerple",
    )


# ---------------------------------------------------------------------------
# Action namespace round-trip
# ---------------------------------------------------------------------------


def test_topology_action_round_trip():
    a = TopologyMutation(layer_idx=2, old_kind="none", new_kind="single_skip")
    assert a.action_name == "topology:2.none_to_single_skip"
    b = TopologyMutation.parse(a.action_name)
    assert b == a


def test_topology_parse_rejects_non_topology():
    with pytest.raises(ValueError):
        TopologyMutation.parse("micro:0.kerple_log_r_init.to_-1")


def test_topology_parse_rejects_malformed():
    with pytest.raises(ValueError):
        TopologyMutation.parse("topology:bad-shape")


# ---------------------------------------------------------------------------
# enumerate_actions
# ---------------------------------------------------------------------------


def test_enumerate_yields_three_swaps_per_layer():
    """4 cross_layer options - 1 current = 3 swaps × 4 layers = 12 actions."""
    model = _make_model(n_layers=4)
    actions = enumerate_topology(model)
    assert len(actions) == 12
    new_kinds = {a.new_kind for a in actions}
    assert new_kinds == {"single_skip", "multi_skip", "hyper"}
    assert all(a.old_kind == "none" for a in actions)


def test_enumerate_skips_already_wrapped_layer():
    model = _make_model(n_layers=4)
    apply_topology(model, TopologyMutation(0, "none", "single_skip"))
    actions = enumerate_topology(model)
    # Layer 0 now wrapped; other 3 layers contribute 9 actions.
    assert all(a.layer_idx != 0 for a in actions)
    assert len(actions) == 9


# ---------------------------------------------------------------------------
# apply_topology
# ---------------------------------------------------------------------------


def test_apply_topology_wraps_cross_connection():
    model = _make_model(n_layers=4)
    assert isinstance(model.cross_connections[1], NoCrossConnection)
    wrapped = apply_topology(model, TopologyMutation(1, "none", "single_skip"))
    assert model.cross_connections[1] is wrapped
    assert isinstance(wrapped, MaskedCross)
    assert isinstance(wrapped.base, NoCrossConnection)
    assert isinstance(wrapped.new, SingleSkip)


def test_apply_topology_function_preserving_at_init():
    """Even at mask=1, fresh-init gates are 0 → output unchanged."""
    model = _make_model(n_layers=4)
    model.eval()
    x = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        out_pre = model(x)
    wrapped = apply_topology(model, TopologyMutation(2, "none", "hyper"))
    wrapped.set_mask(1.0)
    with torch.no_grad():
        out_post = model(x)
    # Gate is 0 in HyperConnection → new branch returns x unchanged.
    assert torch.allclose(out_pre, out_post)


def test_apply_topology_at_mask_zero_is_bytewise_identical():
    model = _make_model(n_layers=4)
    model.eval()
    x = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        out_pre = model(x)
    wrapped = apply_topology(model, TopologyMutation(0, "none", "multi_skip"))
    wrapped.set_mask(0.0)
    with torch.no_grad():
        out_post = model(x)
    assert torch.allclose(out_pre, out_post)


def test_apply_topology_rejects_already_wrapped():
    model = _make_model(n_layers=4)
    apply_topology(model, TopologyMutation(0, "none", "single_skip"))
    with pytest.raises(ValueError):
        apply_topology(model, TopologyMutation(0, "none", "multi_skip"))


def test_apply_topology_rejects_old_kind_mismatch():
    model = _make_model(n_layers=4)
    with pytest.raises(ValueError):
        apply_topology(model, TopologyMutation(0, "hyper", "none"))


# ---------------------------------------------------------------------------
# Dispatcher routing
# ---------------------------------------------------------------------------


def test_dispatcher_includes_topology_actions():
    model = _make_model(n_layers=4)
    pool = enumerate_all_actions(model)
    topo = [a for a in pool if a.startswith("topology:")]
    assert len(topo) == 12


def test_dispatcher_apply_routes_topology():
    model = _make_model(n_layers=4)
    wrapped = apply_mutation(model, "topology:1.none_to_single_skip")
    assert isinstance(wrapped, MaskedCross)
    assert model.cross_connections[1] is wrapped


def test_dispatcher_absorb_replaces_cross_connection():
    model = _make_model(n_layers=4)
    wrapped = apply_mutation(model, "topology:2.none_to_hyper")
    absorb_mutation(model, wrapped, "topology:2.none_to_hyper")
    assert isinstance(model.cross_connections[2], HyperConnection)
    assert not isinstance(model.cross_connections[2], MaskedCross)


# ---------------------------------------------------------------------------
# Snapshot / restore
# ---------------------------------------------------------------------------


def test_snapshot_restore_after_topology_mutation_unwraps_cross():
    from mind.evolution.snapshot import capture, restore
    from mind.training.optimizer import build_optimizer
    model = _make_model(n_layers=4)
    optim = build_optimizer(model)
    snap = capture(model, optim)
    apply_mutation(model, "topology:1.none_to_single_skip")
    assert isinstance(model.cross_connections[1], MaskedCross)
    restore(model, optim, snap)
    assert isinstance(model.cross_connections[1], NoCrossConnection)


def test_snapshot_restore_after_topology_absorb_rolls_back():
    """ADD a topology mutation, ABSORB it, then RESTORE → original cross stays."""
    from mind.evolution.snapshot import capture, restore
    from mind.training.optimizer import build_optimizer
    model = _make_model(n_layers=4)
    optim = build_optimizer(model)
    snap = capture(model, optim)
    wrapped = apply_mutation(model, "topology:1.none_to_multi_skip")
    absorb_mutation(model, wrapped, "topology:1.none_to_multi_skip")
    assert isinstance(model.cross_connections[1], MultiSkip)
    restore(model, optim, snap)
    assert isinstance(model.cross_connections[1], NoCrossConnection)


def test_snapshot_capture_rejects_already_wrapped_cross():
    """Capture must refuse a model with a live MaskedCross — safety guard."""
    from mind.evolution.snapshot import capture
    from mind.training.optimizer import build_optimizer
    model = _make_model(n_layers=4)
    optim = build_optimizer(model)
    apply_topology(model, TopologyMutation(0, "none", "single_skip"))
    with pytest.raises(RuntimeError, match="MaskedCross"):
        capture(model, optim)


# ---------------------------------------------------------------------------
# Depth mutations keep cross_connections aligned
# ---------------------------------------------------------------------------


def test_depth_add_inserts_paired_cross_slot():
    model = _make_model(n_layers=4)
    assert len(model.cross_connections) == 4
    apply_mutation(model, "depth_add:after=1")
    assert len(model.blocks) == 5
    assert len(model.cross_connections) == 5
    # New slot is a NoCrossConnection (default), keeping per-layer parity.
    assert isinstance(model.cross_connections[2], NoCrossConnection)


def test_depth_remove_absorb_drops_paired_cross_slot():
    model = _make_model(n_layers=4)
    wrapped = apply_mutation(model, "depth_remove:layer=2")
    absorb_mutation(model, wrapped, "depth_remove:layer=2")
    assert len(model.blocks) == 3
    assert len(model.cross_connections) == 3


def test_dup_inserts_paired_cross_slot():
    model = _make_model(n_layers=4)
    apply_mutation(model, "dup:layer=1")
    assert len(model.blocks) == 5
    assert len(model.cross_connections) == 5


# ---------------------------------------------------------------------------
# Family parsing
# ---------------------------------------------------------------------------


def test_sampling_family_topology():
    from mind.evolution.sampling import _action_family
    assert _action_family("topology:0.none_to_single_skip") == "topology.single_skip"
    assert _action_family("topology:2.none_to_hyper") == "topology.hyper"


def test_tournament_family_topology():
    from mind.evolution.tournament import _action_family
    assert _action_family("topology:0.none_to_single_skip") == "topology.single_skip"
    assert _action_family("topology:2.none_to_multi_skip") == "topology.multi_skip"


# ---------------------------------------------------------------------------
# MindModel forward sanity with non-default cross connections
# ---------------------------------------------------------------------------


def test_model_forward_with_single_skip_at_layer_2():
    model = _make_model(n_layers=4)
    model.cross_connections[2] = SingleSkip(dim=model.dim, skip_depth=2)
    x = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 8, 64)


def test_model_forward_with_hyper_connection_late_layer():
    model = _make_model(n_layers=4)
    model.cross_connections[3] = HyperConnection(dim=model.dim, k=3)
    x = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 8, 64)
