"""Tests for tournament snapshot/restore (Faz 5).

These run CPU-only against a tiny MindModel — same architecture, smaller
shapes for speed. The goal: byte-exact round-trip through capture/restore,
both with and without an atom-swap applied in between.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from mind.config import MODEL
from mind.evolution.snapshot import (
    TournamentSnapshot,
    capture,
    restore,
    unwrap_masked_blocks,
)
from mind.model.masked_block import MaskedBlock
from mind.model.mind_model import MindModel
from mind.mutations.atom_swap import AtomSwap, apply_atom_swap
from mind.training.optimizer import build_optimizer


def _tiny_model():
    """A toy MindModel: same kuark interface, ~smaller shapes for fast tests."""
    return MindModel(
        vocab_size=128, dim=16, n_layers=2, n_heads=2, head_dim=8,
        ffn_mult=2, max_seq_len=32, tied_embeddings=True,
        position_kind=MODEL.position_kind,
        attention_kind=MODEL.attention_kind,
        ffn_kind=MODEL.ffn_kind,
        norm_kind=MODEL.norm_kind,
        cross_layer_kind=MODEL.cross_layer_kind,
    )


def _state_dict_equal(sd_a: dict, sd_b: dict) -> bool:
    if set(sd_a.keys()) != set(sd_b.keys()):
        return False
    for k in sd_a:
        a, b = sd_a[k], sd_b[k]
        if not torch.equal(a, b):
            return False
    return True


def _do_one_train_step(model, optim):
    """Mutates model weights so the snapshot has something to roll back."""
    tokens = torch.randint(0, 128, (2, 8), dtype=torch.long)
    logits = model(tokens)
    loss = logits.sum()
    optim.zero_grad()
    loss.backward()
    optim.step()


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------


def test_capture_includes_block_embed_final_norm():
    model = _tiny_model()
    optim = build_optimizer(model)
    snap = capture(model, optim)
    assert len(snap.block_states) == 2
    assert "weight" in snap.embed_state
    assert "weight" in snap.final_norm_state


def test_capture_rejects_masked_block_topology():
    model = _tiny_model()
    optim = build_optimizer(model)
    cfg = model.blocks[0].kuark_config
    other_attn = "relu2" if cfg["attention"] == "softmax" else "softmax"
    apply_atom_swap(
        model,
        AtomSwap(layer_idx=0, axis="attention",
                 old_option=cfg["attention"], new_option=other_attn),
    )
    with pytest.raises(RuntimeError, match="MaskedBlock"):
        capture(model, optim)


def test_capture_deep_copies_state():
    model = _tiny_model()
    optim = build_optimizer(model)
    snap = capture(model, optim)
    # Mutate a param in place and confirm the snapshot didn't follow.
    with torch.no_grad():
        before = snap.embed_state["weight"].clone()
        model.tok_embed.weight.add_(1.0)
    assert torch.equal(snap.embed_state["weight"], before)


# ---------------------------------------------------------------------------
# unwrap_masked_blocks
# ---------------------------------------------------------------------------


def test_unwrap_returns_zero_when_no_mask():
    model = _tiny_model()
    assert unwrap_masked_blocks(model) == 0


def test_unwrap_replaces_masked_block_with_base():
    model = _tiny_model()
    cfg = model.blocks[0].kuark_config
    other_attn = "relu2" if cfg["attention"] == "softmax" else "softmax"
    base_before = model.blocks[0]
    apply_atom_swap(
        model,
        AtomSwap(layer_idx=0, axis="attention",
                 old_option=cfg["attention"], new_option=other_attn),
    )
    assert isinstance(model.blocks[0], MaskedBlock)
    assert unwrap_masked_blocks(model) == 1
    assert not isinstance(model.blocks[0], MaskedBlock)
    assert model.blocks[0] is base_before


# ---------------------------------------------------------------------------
# restore — byte-exact round trip
# ---------------------------------------------------------------------------


def test_capture_restore_round_trip_no_changes_byte_exact():
    model = _tiny_model()
    optim = build_optimizer(model)
    snap = capture(model, optim)

    # No training between capture and restore → restore should be a no-op
    # but it must still produce a byte-exact state_dict.
    pre = {k: v.clone() for k, v in model.state_dict().items()}
    restore(model, optim, snap)
    post = model.state_dict()
    assert _state_dict_equal(pre, post)


def test_restore_rolls_back_optimizer_step():
    model = _tiny_model()
    optim = build_optimizer(model)
    snap = capture(model, optim)
    pre = {k: v.clone() for k, v in model.state_dict().items()}

    _do_one_train_step(model, optim)
    post_step = {k: v.clone() for k, v in model.state_dict().items()}
    assert not _state_dict_equal(pre, post_step), "training step didn't move weights"

    restore(model, optim, snap)
    rolled = model.state_dict()
    assert _state_dict_equal(pre, rolled), "restore did not roll back to snapshot"


def test_restore_unwraps_masked_block_then_loads_state():
    model = _tiny_model()
    optim = build_optimizer(model)
    snap = capture(model, optim)
    pre = {k: v.clone() for k, v in model.state_dict().items()}

    cfg = model.blocks[0].kuark_config
    other_attn = "relu2" if cfg["attention"] == "softmax" else "softmax"
    apply_atom_swap(
        model,
        AtomSwap(layer_idx=0, axis="attention",
                 old_option=cfg["attention"], new_option=other_attn),
    )
    # Now do a training step on the masked topology; weights move further.
    _do_one_train_step(model, optim)
    assert isinstance(model.blocks[0], MaskedBlock)

    restore(model, optim, snap)
    assert not isinstance(model.blocks[0], MaskedBlock), "MaskedBlock not unwrapped"
    rolled = model.state_dict()
    assert _state_dict_equal(pre, rolled)


def test_restore_rolls_back_rng_state():
    model = _tiny_model()
    optim = build_optimizer(model)
    torch.manual_seed(123)
    snap = capture(model, optim)

    # Burn some RNG to move the state forward.
    _ = torch.randn(100)
    _ = torch.randint(0, 1000, (10,))

    restore(model, optim, snap)
    after_a = torch.randn(5)
    restore(model, optim, snap)
    after_b = torch.randn(5)
    assert torch.equal(after_a, after_b), "RNG not restored deterministically"


def test_restore_complains_on_block_count_mismatch():
    model = _tiny_model()
    optim = build_optimizer(model)
    snap = capture(model, optim)
    snap.block_states = snap.block_states[:1]   # corrupt
    with pytest.raises(RuntimeError, match="after topology rollback"):
        restore(model, optim, snap)
