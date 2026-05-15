"""Faz 12 integration — width mutations through the full
apply → forward → backward → absorb → snapshot/restore cycle.

Mirrors test_macro_depth_e2e.py and test_topology_e2e.py for the L5 family.
Unit tests in test_macro_width.py exercise Net2WiderNet at the FFN level;
this file confirms the same path survives the runtime stages the orchestrator
walks during a real tournament:

  1. apply width:1.ffn.h<o>_to_h<n> → MaskedBlock wraps blocks[1]
  2. forward at mask=0 (byte-exact baseline)
  3. step mask 0 → 1 + forward + backward + AdamW.step
  4. absorb → blocks[1] now holds the wider Block (FFN hidden grew)
  5. snapshot/restore round-trip rolls back to the narrow block
"""
from __future__ import annotations

import torch

from mind.evolution.snapshot import capture, restore, restore_model_only
from mind.mutations.dispatcher import (
    absorb as absorb_mutation,
    apply as apply_mutation,
)
from mind.mutations.macro_width import WIDTH_STEP
from mind.model.block import Block
from mind.model.masked_block import MaskedBlock
from mind.model.mind_model import MindModel
from mind.training.optimizer import build_optimizer


def _tiny_model(ffn_mult: int = 3, n_layers: int = 3) -> MindModel:
    torch.manual_seed(0)
    return MindModel(
        vocab_size=64, dim=8, n_layers=n_layers, n_heads=2, head_dim=4,
        ffn_mult=ffn_mult, max_seq_len=16, tied_embeddings=True,
        position_kind="kerple",
    )


def _train_step(model: MindModel, optim, x: torch.Tensor, y: torch.Tensor) -> float:
    optim.zero_grad(set_to_none=True)
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
    )
    loss.backward()
    optim.step()
    return float(loss.item())


def test_width_full_cycle_apply_forward_backward_absorb():
    """Apply → forward + backward + step → absorb. The wider block must end up
    in model.blocks[idx] with the new (larger) hidden dim, and forward must
    keep working on the absorbed model."""
    model = _tiny_model()
    x = torch.randint(0, 64, (2, 4))
    y = torch.randint(0, 64, (2, 4))

    old_h = model.blocks[1].strategy.ffn.up_proj.weight.shape[0]
    new_h = old_h + WIDTH_STEP
    action_name = f"width:1.ffn.h{old_h}_to_h{new_h}"

    wrapped = apply_mutation(model, action_name)
    assert isinstance(wrapped, MaskedBlock)
    assert model.blocks[1] is wrapped

    # Function-preserving baseline at mask=0.
    model.eval()
    with torch.no_grad():
        pre = model(x)
    model.train()

    # Ramp mask, then forward+backward+step. AdamW must accept the new wider
    # parameters as well as the original ones (warm_init + Net2WiderNet output).
    wrapped.step_mask(ramp_steps=1)
    assert float(wrapped.mask.item()) == 1.0

    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    loss = _train_step(model, optim, x, y)
    assert torch.isfinite(torch.tensor(loss))

    # Absorb: the wider Block replaces the wrapper.
    absorb_mutation(model, wrapped, action_name)
    assert isinstance(model.blocks[1], Block)
    assert not isinstance(model.blocks[1], MaskedBlock)
    assert model.blocks[1].strategy.ffn.up_proj.weight.shape[0] == new_h

    with torch.no_grad():
        post = model(x)
    assert post.shape == pre.shape


def test_width_snapshot_restore_rolls_back_to_narrow():
    """Snapshot a narrow model, apply width grow, then restore — the model
    must return to the pre-mutation narrow state."""
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)

    snap = capture(model, optim)
    old_h = model.blocks[2].strategy.ffn.up_proj.weight.shape[0]
    new_h = old_h + WIDTH_STEP

    apply_mutation(model, f"width:2.ffn.h{old_h}_to_h{new_h}")
    assert isinstance(model.blocks[2], MaskedBlock)

    # Drive one training step on the wrapped model (the wrapper holds wider
    # params via MaskedBlock.new and the optimizer wraps those, so this would
    # OOM/shape-mismatch if anything is wired wrong).
    x = torch.randint(0, 64, (1, 4))
    y = torch.randint(0, 64, (1, 4))
    optim2 = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    _train_step(model, optim2, x, y)

    restore(model, optim, snap)
    assert isinstance(model.blocks[2], Block)
    assert model.blocks[2].strategy.ffn.up_proj.weight.shape[0] == old_h


def test_width_real_rollback_after_commit_mimics_watchdog():
    """Faz 12 watchdog path: snapshot pre-commit, apply+absorb width grow,
    train a few steps on the wider model, then perform a watchdog-style
    rollback via restore_model_only + fresh optim + optim_state load.

    This exercises the *exact* sequence engine.py runs when tick_watchdog
    triggers. The model must end up at the narrow shape with the original
    weights, and the optimizer must wrap shape-compatible params.
    """
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    x = torch.randint(0, 64, (1, 4))
    y = torch.randint(0, 64, (1, 4))

    # 1. Pre-commit snapshot (orchestrator captures this BEFORE applying any
    #    probe mutation, so the model is in its narrow pre-mutation state).
    pre_commit_snapshot = capture(model, optim)
    pre_h = model.blocks[0].strategy.ffn.up_proj.weight.shape[0]
    pre_w = model.blocks[0].strategy.ffn.up_proj.weight.detach().clone()

    # 2. Apply + immediately absorb a width grow (collapsed COMMIT path).
    new_h = pre_h + WIDTH_STEP
    action = f"width:0.ffn.h{pre_h}_to_h{new_h}"
    wrapped = apply_mutation(model, action)
    wrapped.set_mask(1.0)
    absorb_mutation(model, wrapped, action)
    assert model.blocks[0].strategy.ffn.up_proj.weight.shape[0] == new_h

    # 3. Engine rebuilds optim after absorb (as orchestrator already does).
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    for _ in range(3):
        _train_step(model, optim, x, y)

    # 4. Watchdog trigger: restore model only, then rebuild optim, then load
    #    the pre-commit optim state into the *new* optimizer.
    restore_model_only(model, pre_commit_snapshot)
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    optim.load_state_dict(pre_commit_snapshot.optim_state)

    # 5. Verify: shape and weights back to pre-commit; one more training step
    #    must run without shape errors.
    assert model.blocks[0].strategy.ffn.up_proj.weight.shape[0] == pre_h
    assert torch.equal(model.blocks[0].strategy.ffn.up_proj.weight, pre_w)
    _train_step(model, optim, x, y)


def test_width_optimizer_warm_after_absorb_has_correct_param_count():
    """Width mutation grows total param count — build_optimizer must wrap
    every new parameter, including the wider FFN weights."""
    model = _tiny_model()
    pre_total = sum(p.numel() for p in model.parameters())
    old_h = model.blocks[0].strategy.ffn.up_proj.weight.shape[0]
    new_h = old_h + WIDTH_STEP
    wrapped = apply_mutation(model, f"width:0.ffn.h{old_h}_to_h{new_h}")
    wrapped.set_mask(1.0)
    absorb_mutation(model, wrapped, f"width:0.ffn.h{old_h}_to_h{new_h}")

    post_total = sum(p.numel() for p in model.parameters())
    # SwiGLU: 3 projections × (h_new - h_old) × dim added.
    dim = model.blocks[0].strategy.ffn.up_proj.weight.shape[1]
    expected_delta = 3 * (new_h - old_h) * dim
    assert post_total - pre_total == expected_delta

    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    optim_params = sum(p.numel() for g in optim.param_groups for p in g["params"])
    assert optim_params == post_total


def test_sequential_width_grows_on_different_layers_stack():
    """Two width mutations on different layers absorb cleanly; both end up
    wider, the rest stay at their original hidden dim."""
    model = _tiny_model(n_layers=4)
    h0 = model.blocks[0].strategy.ffn.up_proj.weight.shape[0]
    h2 = model.blocks[2].strategy.ffn.up_proj.weight.shape[0]

    action_a = f"width:0.ffn.h{h0}_to_h{h0 + WIDTH_STEP}"
    action_b = f"width:2.ffn.h{h2}_to_h{h2 + WIDTH_STEP}"
    wrapped_a = apply_mutation(model, action_a)
    wrapped_a.set_mask(1.0)
    absorb_mutation(model, wrapped_a, action_a)
    wrapped_b = apply_mutation(model, action_b)
    wrapped_b.set_mask(1.0)
    absorb_mutation(model, wrapped_b, action_b)

    assert model.blocks[0].strategy.ffn.up_proj.weight.shape[0] == h0 + WIDTH_STEP
    assert model.blocks[2].strategy.ffn.up_proj.weight.shape[0] == h2 + WIDTH_STEP
    assert model.blocks[1].strategy.ffn.up_proj.weight.shape[0] == h0
    assert model.blocks[3].strategy.ffn.up_proj.weight.shape[0] == h0
    x = torch.randint(0, 64, (1, 4))
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 4, 64)
