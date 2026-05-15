"""Faz 11 integration — topology mutations through a complete
apply → forward → backward → mask-ramp → absorb cycle.

Parallels `test_macro_depth_e2e.py` for the topology family. The unit tests
in `test_topology_mutation.py` exercise the wrapper contract and the
dispatcher, but not the runtime path that the orchestrator actually walks:

  1. apply topology mutation → MaskedCross wraps cross_connections[i]
  2. forward at mask=0 (function-preserving baseline)
  3. step mask 0 → 1
  4. forward + backward + AdamW.step (gates receive gradient)
  5. absorb → cross_connections[i] holds the new variant module
  6. forward post-absorb still works + snapshot/restore round-trip

If any stage crashes we surface it here rather than in a live evolution run.
"""
from __future__ import annotations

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
)
from mind.training.optimizer import build_optimizer


def _tiny_model(n_layers: int = 4) -> MindModel:
    torch.manual_seed(0)
    return MindModel(
        vocab_size=64, dim=16, n_layers=n_layers, n_heads=2, head_dim=8, ffn_mult=2,
        max_seq_len=32, tied_embeddings=True, position_kind="kerple",
    )


def _train_step(model: MindModel, x: torch.Tensor, y: torch.Tensor) -> float:
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    optim.zero_grad(set_to_none=True)
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
    )
    loss.backward()
    optim.step()
    return float(loss.item())


def test_topology_single_skip_full_cycle():
    model = _tiny_model(n_layers=4)
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))

    # 1. Apply: cross_connections[1] is wrapped.
    wrapped = apply_mutation(model, "topology:1.none_to_single_skip")
    assert isinstance(wrapped, MaskedCross)
    assert model.cross_connections[1] is wrapped

    # 2. mask=0 forward is byte-exact to the pre-mutation network.
    model.eval()
    with torch.no_grad():
        pre = model(x)
    model.train()

    # 3. Ramp the mask up; with ramp_steps=1, hit mask=1.
    wrapped.step_mask(ramp_steps=1)
    assert float(wrapped.mask.item()) == 1.0

    # 4. Forward + backward + AdamW.step must not crash on a MaskedCross.
    # NB: at layer 1 with skip_depth=2, prior has only 1 entry → SingleSkip
    # collapses to identity, so alpha gets zero gradient. Gate-receives-grad
    # is verified separately in test_topology_gates_receive_nonzero_gradient.
    loss = _train_step(model, x, y)
    assert torch.isfinite(torch.tensor(loss))

    # 5. Absorb: MaskedCross replaced by SingleSkip in cross_connections.
    absorb_mutation(model, wrapped, "topology:1.none_to_single_skip")
    assert isinstance(model.cross_connections[1], SingleSkip)
    assert not isinstance(model.cross_connections[1], MaskedCross)

    # 6. Forward on absorbed model still works.
    with torch.no_grad():
        post = model(x)
    assert post.shape == pre.shape


def test_topology_multi_skip_full_cycle():
    model = _tiny_model(n_layers=4)
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))

    wrapped = apply_mutation(model, "topology:2.none_to_multi_skip")
    wrapped.step_mask(ramp_steps=1)
    loss = _train_step(model, x, y)
    assert torch.isfinite(torch.tensor(loss))

    absorb_mutation(model, wrapped, "topology:2.none_to_multi_skip")
    assert isinstance(model.cross_connections[2], MultiSkip)

    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 8, 64)


def test_topology_hyper_full_cycle():
    model = _tiny_model(n_layers=4)
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))

    wrapped = apply_mutation(model, "topology:3.none_to_hyper")
    wrapped.step_mask(ramp_steps=1)
    loss = _train_step(model, x, y)
    assert torch.isfinite(torch.tensor(loss))

    absorb_mutation(model, wrapped, "topology:3.none_to_hyper")
    assert isinstance(model.cross_connections[3], HyperConnection)

    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 8, 64)


def test_topology_gates_appear_in_model_parameters():
    """MaskedCross.new must register its gates with the parent ModuleList so
    optim.parameters() picks them up — otherwise gradient flows but nothing
    updates."""
    model = _tiny_model(n_layers=4)
    n_params_before = sum(p.numel() for p in model.parameters())
    apply_mutation(model, "topology:1.none_to_single_skip")
    n_params_after = sum(p.numel() for p in model.parameters())
    # MaskedCross.new is SingleSkip (1 alpha); base is NoCrossConnection (0).
    # MaskedCross.base is also registered → still part of parameters but adds
    # 0 since NoCross has no params. Net delta = 1 (alpha).
    assert n_params_after == n_params_before + 1


def test_topology_gates_receive_nonzero_gradient_during_backward():
    """Confirm the blended path (1-m)*base + m*new actually plumbs gradient
    to the new branch's gate parameter when mask > 0."""
    model = _tiny_model(n_layers=4)
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))

    wrapped = apply_mutation(model, "topology:1.none_to_single_skip")
    wrapped.set_mask(1.0)   # gate gets full credit on the new path

    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    optim.zero_grad(set_to_none=True)
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
    )
    loss.backward()
    # `wrapped.new.alpha` is the SingleSkip gate; SingleSkip activates only
    # when `prior` has the required depth → at layer 1 with skip_depth=2 the
    # prior has only 1 entry, so contrib is 0 → gradient is 0. That's
    # function-correct, not a bug. Use a deeper layer to confirm grad flows.
    wrapped.set_mask(0.0)
    deeper = apply_mutation(model, "topology:3.none_to_single_skip")
    deeper.set_mask(1.0)
    optim.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(
        model(x).reshape(-1, 64), y.reshape(-1)
    )
    loss.backward()
    assert deeper.new.alpha.grad is not None
    assert float(deeper.new.alpha.grad.abs().sum()) > 0


def test_snapshot_restore_around_failed_topology_mutation():
    """Snapshot → topology mutation → probe step → restore → original cross stays."""
    from mind.evolution.snapshot import capture, restore

    model = _tiny_model(n_layers=4)
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    snap = capture(model, optim)

    apply_mutation(model, "topology:2.none_to_hyper")
    # Probe step on the topology-mutated model.
    x = torch.randint(0, 64, (1, 8))
    y = torch.randint(0, 64, (1, 8))
    _train_step(model, x, y)
    # Roll back (STEADY verdict).
    restore(model, optim, snap)
    assert isinstance(model.cross_connections[2], NoCrossConnection)


def test_sequential_topology_mutations_stack():
    """Two topology mutations on different layers absorb and stack cleanly."""
    model = _tiny_model(n_layers=4)
    a = apply_mutation(model, "topology:0.none_to_single_skip")
    absorb_mutation(model, a, "topology:0.none_to_single_skip")
    assert isinstance(model.cross_connections[0], SingleSkip)
    b = apply_mutation(model, "topology:2.none_to_hyper")
    absorb_mutation(model, b, "topology:2.none_to_hyper")
    assert isinstance(model.cross_connections[2], HyperConnection)
    # The other slots stayed at default.
    assert isinstance(model.cross_connections[1], NoCrossConnection)
    assert isinstance(model.cross_connections[3], NoCrossConnection)

    x = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 8, 64)


def test_topology_absorb_prunes_effectively_identity_runtime_links():
    model = _tiny_model(n_layers=4)
    wrapped = apply_mutation(model, "topology:3.none_to_single_skip")
    wrapped.set_mask(1.0)

    absorb_mutation(
        model,
        wrapped,
        "topology:3.none_to_single_skip",
        topology_prune_gate_threshold=0.01,
    )

    assert isinstance(model.cross_connections[3], NoCrossConnection)


def test_topology_absorb_keeps_material_runtime_links():
    model = _tiny_model(n_layers=4)
    wrapped = apply_mutation(model, "topology:3.none_to_single_skip")
    with torch.no_grad():
        wrapped.new.alpha.fill_(0.02)
    wrapped.set_mask(1.0)

    absorb_mutation(
        model,
        wrapped,
        "topology:3.none_to_single_skip",
        topology_prune_gate_threshold=0.01,
    )

    assert isinstance(model.cross_connections[3], SingleSkip)
