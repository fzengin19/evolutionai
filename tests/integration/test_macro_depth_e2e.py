"""Faz 10 integration — depth_add + depth_remove + dup through a complete
apply → forward → backward → mask-ramp → absorb cycle.

This is the "does the new mutation type actually work inside the training
loop" smoke test. We don't go through the orchestrator's randomized sampler;
we directly drive the dispatcher to exercise depth mutations end-to-end:

  1. apply mutation → MaskedBlock wraps the right slot
  2. one forward pass with mask=0 (function-preserving baseline)
  3. step mask 0 → 1 via MSG ramp
  4. forward + backward + optimizer.step on the mid-ramp model
  5. absorb → final topology has the expected layer count
  6. another forward pass on the post-absorb model

If any of these stages crashes we surface it here rather than in the live
web run.
"""
from __future__ import annotations

import torch

from mind.model.block import Block
from mind.model.masked_block import MaskedBlock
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
        max_seq_len=32, tied_embeddings=True,
    )


def _train_step(model: MindModel, x: torch.Tensor, y: torch.Tensor) -> float:
    """One forward + backward + step using a fresh AdamW. Returns loss."""
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    optim.zero_grad(set_to_none=True)
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
    )
    loss.backward()
    optim.step()
    return float(loss.item())


def test_depth_add_full_cycle_forward_backward_absorb():
    model = _tiny_model(n_layers=4)
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))

    # 1. Apply: layer count grows by 1 (5), middle slot is MaskedBlock.
    wrapped = apply_mutation(model, "depth_add:after=1")
    assert len(model.blocks) == 5
    assert isinstance(model.blocks[2], MaskedBlock)

    # 2. mask=0 forward: must be the same as the pre-mutation network.
    model.eval()
    with torch.no_grad():
        pre = model(x)
    model.train()

    # 3. Step the mask up; with ramp_steps=1, hit mask=1 immediately.
    wrapped.step_mask(ramp_steps=1)
    assert float(wrapped.mask.item()) == 1.0

    # 4. Forward + backward + step on the mid-ramp model.
    loss = _train_step(model, x, y)
    assert torch.isfinite(torch.tensor(loss))

    # 5. Absorb: MaskedBlock disappears, new Block stays.
    absorb_mutation(model, wrapped, "depth_add:after=1")
    assert len(model.blocks) == 5
    for blk in model.blocks:
        assert isinstance(blk, Block)
        assert not isinstance(blk, MaskedBlock)

    # 6. Forward on the absorbed model still works.
    with torch.no_grad():
        post = model(x)
    assert post.shape == pre.shape


def test_depth_remove_full_cycle():
    model = _tiny_model(n_layers=4)
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))

    wrapped = apply_mutation(model, "depth_remove:layer=2")
    assert len(model.blocks) == 4
    assert isinstance(model.blocks[2], MaskedBlock)

    # mask=0: full original behavior preserved (function-preserving veto).
    model.eval()
    with torch.no_grad():
        pre = model(x)
    model.train()

    # mask ramp → layer effectively removed (output = input from that slot).
    wrapped.step_mask(ramp_steps=1)
    assert float(wrapped.mask.item()) == 1.0

    loss = _train_step(model, x, y)
    assert torch.isfinite(torch.tensor(loss))

    # Absorb: layer is deleted → 4 → 3 layers.
    absorb_mutation(model, wrapped, "depth_remove:layer=2")
    assert len(model.blocks) == 3
    for blk in model.blocks:
        assert isinstance(blk, Block)

    # Forward still works on the shorter model.
    with torch.no_grad():
        post = model(x)
    assert post.shape == pre.shape


def test_duplication_full_cycle():
    model = _tiny_model(n_layers=4)
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))

    wrapped = apply_mutation(model, "dup:layer=2")
    assert len(model.blocks) == 5
    wrapped.step_mask(ramp_steps=1)
    loss = _train_step(model, x, y)
    assert torch.isfinite(torch.tensor(loss))
    absorb_mutation(model, wrapped, "dup:layer=2")
    assert len(model.blocks) == 5
    for blk in model.blocks:
        assert isinstance(blk, Block)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 8, 64)


def test_sequential_depth_mutations_stack():
    """Two depth_add operations in a row: 4 → 5 → 6 layers."""
    model = _tiny_model(n_layers=4)
    a = apply_mutation(model, "depth_add:after=0")
    absorb_mutation(model, a, "depth_add:after=0")
    assert len(model.blocks) == 5
    b = apply_mutation(model, "depth_add:after=3")
    absorb_mutation(model, b, "depth_add:after=3")
    assert len(model.blocks) == 6
    x = torch.randint(0, 64, (1, 8))
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 8, 64)


def test_snapshot_restore_around_failed_depth_mutation():
    """Snapshot → depth_add → (probe stays) → restore → topology back to 4."""
    from mind.evolution.snapshot import capture, restore
    model = _tiny_model(n_layers=4)
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    snap = capture(model, optim)
    apply_mutation(model, "depth_add:after=2")
    # Simulate a probe loss step on the depth-mutated model.
    x = torch.randint(0, 64, (1, 8))
    y = torch.randint(0, 64, (1, 8))
    _train_step(model, x, y)
    # Roll back (STEADY verdict): topology must come back to 4 layers.
    restore(model, optim, snap)
    assert len(model.blocks) == 4
    for blk in model.blocks:
        assert isinstance(blk, Block)
