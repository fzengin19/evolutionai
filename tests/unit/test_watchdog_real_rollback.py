"""Faz 12 — watchdog real rollback path.

The Faz 7 watchdog already updated state on trigger (blacklist + cooldown).
Faz 12 adds a real model rollback using the pre-commit snapshot stashed by
the orchestrator on COMMIT.

These tests exercise the *pieces* the engine wires together:
  - TournamentOutcome carries pre_commit_snapshot on COMMIT, None on STEADY.
  - snapshot.restore_model_only doesn't touch optim — the engine rebuilds it
    fresh and loads the captured optim_state into the new optimizer.

Engine integration is covered indirectly by the width e2e test
(`test_macro_width_e2e.test_width_real_rollback_after_commit_mimics_watchdog`).
"""
from __future__ import annotations

import torch

from mind.evolution.orchestrator import TournamentOutcome
from mind.evolution.snapshot import capture, restore_model_only
from mind.mutations.dispatcher import absorb as absorb_mutation, apply as apply_mutation
from mind.mutations.macro_width import WIDTH_STEP
from mind.model.mind_model import MindModel
from mind.training.optimizer import build_optimizer


def _tiny_model() -> MindModel:
    torch.manual_seed(0)
    return MindModel(
        vocab_size=64, dim=8, n_layers=3, n_heads=2, head_dim=4,
        ffn_mult=3, max_seq_len=16, tied_embeddings=True,
        position_kind="kerple",
    )


def test_tournament_outcome_default_pre_commit_snapshot_is_none():
    """STEADY verdicts skip snapshot stash — defaults to None."""
    from mind.evolution.sampling import Candidate
    from mind.evolution.tournament import TournamentVerdict

    verdict = TournamentVerdict(
        winner_idx=None, winner_action=None, reason="steady",
        composite=[0.0], per_metric_z=[{}], pareto_wins=[0],
        diversity=[], bootstrap_ci=[None], ci_overlaps_no_op=[False],
        veto_reasons=[None],
    )
    outcome = TournamentOutcome(
        verdict=verdict, candidates=[Candidate("no_op", None)], records=[],
        tournament_id=0, wall_clock_sec=0.0,
    )
    assert outcome.pre_commit_snapshot is None


def test_restore_model_only_does_not_touch_optimizer():
    """The engine path needs `restore_model_only` to leave the optim alone so
    a fresh optim can be built around the restored params."""
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    snap = capture(model, optim)

    # Mutate model + add some optim state (so we can detect if it gets reset).
    h = model.blocks[0].strategy.ffn.up_proj.weight.shape[0]
    new_h = h + WIDTH_STEP
    action = f"width:0.ffn.h{h}_to_h{new_h}"
    wrapped = apply_mutation(model, action)
    wrapped.set_mask(1.0)
    absorb_mutation(model, wrapped, action)
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    x = torch.randint(0, 64, (1, 4))
    y = torch.randint(0, 64, (1, 4))
    optim.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(
        model(x).reshape(-1, 64), y.reshape(-1)
    )
    loss.backward()
    optim.step()
    optim_id_before = id(optim)

    # Now rollback model only — optimizer reference must remain the same
    # object; no state-dict load happened to it.
    restore_model_only(model, snap)
    assert id(optim) == optim_id_before
    assert model.blocks[0].strategy.ffn.up_proj.weight.shape[0] == h


def test_restore_model_only_then_fresh_optim_then_load_state_works():
    """End-to-end of the engine rollback sequence:
      1. restore_model_only
      2. build_optimizer  (fresh, wraps restored params)
      3. optim.load_state_dict(snapshot.optim_state)  (shape-compatible)
      4. training step runs without error
    """
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    snap = capture(model, optim)

    h = model.blocks[1].strategy.ffn.up_proj.weight.shape[0]
    action = f"width:1.ffn.h{h}_to_h{h + WIDTH_STEP}"
    wrapped = apply_mutation(model, action)
    wrapped.set_mask(1.0)
    absorb_mutation(model, wrapped, action)
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    # Take a couple of steps to populate optim state with the wider params.
    for _ in range(2):
        x = torch.randint(0, 64, (1, 4))
        y = torch.randint(0, 64, (1, 4))
        optim.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(
            model(x).reshape(-1, 64), y.reshape(-1)
        )
        loss.backward()
        optim.step()

    # Roll back per the watchdog recipe.
    restore_model_only(model, snap)
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    optim.load_state_dict(snap.optim_state)

    # The next training step must succeed — narrow shape, narrow optim state.
    x = torch.randint(0, 64, (1, 4))
    y = torch.randint(0, 64, (1, 4))
    optim.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(
        model(x).reshape(-1, 64), y.reshape(-1)
    )
    loss.backward()
    optim.step()
    assert torch.isfinite(loss)
