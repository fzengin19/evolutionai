"""Tournament snapshot — freeze the engine state so every probe starts equal.

A tournament is a controlled experiment: every candidate must start from the
exact same model, optimizer, scaler, and RNG state. The snapshot captures
that state; `restore()` rolls everything back.

Topology gotcha: `apply_atom_swap` wraps a `Block` in a `MaskedBlock`, which
is a *structural* change `state_dict.load` alone can't undo. `restore()`
first unwraps any MaskedBlocks back to their `.base`, then loads the saved
state_dicts. Round-trip is byte-exact when no commit happens.

See `docs/specs/SELECTION_ENGINE_SPEC.md §7`.
"""
from __future__ import annotations

import copy
import io
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from mind.model.masked_block import MaskedBlock
from mind.model.masked_cross import MaskedCross


@dataclass
class TournamentSnapshot:
    # Live Block references captured at snapshot time (Faz 10).
    # `restore()` rebuilds `model.blocks` from this list, which natively
    # handles depth-mutation rollback: any MaskedBlock/IdentityBlock inserted
    # mid-probe is dropped because it isn't in `block_refs`, and any layer
    # removed mid-probe re-appears because its reference is preserved here.
    block_refs: list = field(default_factory=list)
    # Cross-connection refs (Faz 11). Parallel to block_refs; same rationale
    # — rebuilding `model.cross_connections` from this list rolls back any
    # topology mutation (MaskedCross wrapper drops) and any depth-mutation
    # alignment changes in one assignment.
    cross_connection_refs: list = field(default_factory=list)
    cross_connection_states: list[dict] = field(default_factory=list)
    block_states: list[dict] = field(default_factory=list)
    embed_state: dict = field(default_factory=dict)
    final_norm_state: dict = field(default_factory=dict)
    lm_head_state: dict | None = None     # None when tied_embeddings=True
    optim_state: dict = field(default_factory=dict)
    scaler_state: dict | None = None
    rng_torch: bytes = b""
    rng_cuda: list[bytes] | None = None
    rng_numpy: dict[str, Any] = field(default_factory=dict)
    rng_python: object | None = None

    pre_event_val_loss: float = float("nan")
    pre_event_bucket_loss: dict[str, float] = field(default_factory=dict)
    no_op_grad_norm_p99: float = float("nan")
    no_op_train_val_gap: float = float("nan")
    tournament_index: int = 0


def _clone_state(sd: dict) -> dict:
    """Deep-copy a state_dict so subsequent in-place ops don't mutate the snapshot."""
    return {k: v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
            for k, v in sd.items()}


def _optim_to_snapshot(optim: torch.optim.Optimizer) -> dict:
    """Serialize-then-deserialize trick gives us a truly independent copy.

    `optim.state_dict()` returns nested tensors that share memory with the
    live optimizer; deep-copying tensors directly is brittle (tensor sharing
    inside the state can break). Pickle through a BytesIO is the canonical
    fix and what PyTorch's checkpoint helpers do internally.
    """
    buf = io.BytesIO()
    torch.save(optim.state_dict(), buf)
    buf.seek(0)
    return torch.load(buf, weights_only=False)


def _scaler_to_snapshot(scaler: torch.amp.GradScaler | None) -> dict | None:
    if scaler is None:
        return None
    buf = io.BytesIO()
    torch.save(scaler.state_dict(), buf)
    buf.seek(0)
    return torch.load(buf, weights_only=False)


def capture(
    model,
    optim: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None = None,
    *,
    pre_event_val_loss: float = float("nan"),
    pre_event_bucket_loss: dict[str, float] | None = None,
    tournament_index: int = 0,
) -> TournamentSnapshot:
    """Snapshot model, optimizer, scaler, RNG. Byte-exact reproducible.

    `model` must already be unwrapped (no MaskedBlock); callers in the engine
    state machine guarantee this by only entering EVALUATING from STEADY.
    """
    # Defensive: if any MaskedBlock is present at capture time, we'd snapshot
    # the wrong topology. Surface it clearly rather than silently corrupting.
    for i, blk in enumerate(model.blocks):
        if isinstance(blk, MaskedBlock):
            raise RuntimeError(
                f"snapshot.capture: model.blocks[{i}] is a MaskedBlock — "
                f"the engine must unwrap before snapshotting. Topology = unstable."
            )
    cross_list = getattr(model, "cross_connections", None)
    if cross_list is not None:
        for i, cc in enumerate(cross_list):
            if isinstance(cc, MaskedCross):
                raise RuntimeError(
                    f"snapshot.capture: model.cross_connections[{i}] is a "
                    f"MaskedCross — the engine must unwrap before snapshotting."
                )

    block_refs = list(model.blocks)
    block_states = [_clone_state(b.state_dict()) for b in model.blocks]
    cross_refs: list = []
    cross_states: list[dict] = []
    if cross_list is not None:
        cross_refs = list(cross_list)
        cross_states = [_clone_state(cc.state_dict()) for cc in cross_list]
    embed_state = _clone_state(model.tok_embed.state_dict())
    final_norm_state = _clone_state(model.final_norm.state_dict())
    lm_head_state = None
    if not getattr(model, "tied_embeddings", True) and model.lm_head is not None:
        lm_head_state = _clone_state(model.lm_head.state_dict())

    return TournamentSnapshot(
        block_refs=block_refs,
        cross_connection_refs=cross_refs,
        cross_connection_states=cross_states,
        block_states=block_states,
        embed_state=embed_state,
        final_norm_state=final_norm_state,
        lm_head_state=lm_head_state,
        optim_state=_optim_to_snapshot(optim),
        scaler_state=_scaler_to_snapshot(scaler),
        rng_torch=bytes(torch.get_rng_state().tolist()),
        rng_cuda=[bytes(s.tolist()) for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None,
        rng_numpy={"state": np.random.get_state()},
        rng_python=random.getstate(),
        pre_event_val_loss=pre_event_val_loss,
        pre_event_bucket_loss=dict(pre_event_bucket_loss or {}),
        tournament_index=tournament_index,
    )


def unwrap_masked_blocks(model) -> int:
    """Replace every MaskedBlock with its `.base`. Returns count unwrapped."""
    n = 0
    for i, blk in enumerate(model.blocks):
        if isinstance(blk, MaskedBlock):
            model.blocks[i] = blk.base
            n += 1
    return n


def restore_model_only(model, snapshot: TournamentSnapshot) -> None:
    """Roll only the **model** (blocks/cross/embed/norm/head) back to snapshot.

    Used by Faz 12 watchdog rollback: after a COMMIT, the engine's optimizer
    references the post-absorb (potentially wider) parameters, so loading the
    pre-commit optimizer state into it would shape-mismatch on width changes.
    The caller is expected to follow this with `build_optimizer(model)` then
    `optim.load_state_dict(snapshot.optim_state)` so the fresh optimizer wraps
    the *restored* params before momentum buffers reload.

    Order matters: rewire ModuleList → load weights → final_norm/embed/head.
    """
    from torch import nn as _nn
    if snapshot.block_refs:
        model.blocks = _nn.ModuleList(snapshot.block_refs)
    else:
        unwrap_masked_blocks(model)

    if hasattr(model, "cross_connections") and snapshot.cross_connection_refs:
        model.cross_connections = _nn.ModuleList(snapshot.cross_connection_refs)

    if len(snapshot.block_states) != len(model.blocks):
        raise RuntimeError(
            f"snapshot has {len(snapshot.block_states)} blocks but model has "
            f"{len(model.blocks)} after topology rollback."
        )

    for blk, sd in zip(model.blocks, snapshot.block_states):
        blk.load_state_dict(sd, strict=True)
    if (
        hasattr(model, "cross_connections")
        and snapshot.cross_connection_states
        and len(snapshot.cross_connection_states) == len(model.cross_connections)
    ):
        for cc, sd in zip(model.cross_connections, snapshot.cross_connection_states):
            cc.load_state_dict(sd, strict=True)
    model.tok_embed.load_state_dict(snapshot.embed_state, strict=True)
    model.final_norm.load_state_dict(snapshot.final_norm_state, strict=True)
    if snapshot.lm_head_state is not None and getattr(model, "lm_head", None) is not None:
        model.lm_head.load_state_dict(snapshot.lm_head_state, strict=True)


def restore(
    model,
    optim: torch.optim.Optimizer,
    snapshot: TournamentSnapshot,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    """Roll model/optim/scaler/RNG back to snapshot. Byte-exact on clean state.

    Order matters:
      1. Rewrite model blocks/cross/embed/norm/head via `restore_model_only`.
      2. Optimizer state — buffers can reference parameter tensors, so do this
         AFTER model state is in place.
      3. Scaler + RNG — last; these are independent.
    """
    restore_model_only(model, snapshot)
    optim.load_state_dict(snapshot.optim_state)
    if scaler is not None and snapshot.scaler_state is not None:
        scaler.load_state_dict(snapshot.scaler_state)
    torch.set_rng_state(torch.tensor(list(snapshot.rng_torch), dtype=torch.uint8))
    if snapshot.rng_cuda is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([
            torch.tensor(list(state), dtype=torch.uint8) for state in snapshot.rng_cuda
        ])
    np.random.set_state(snapshot.rng_numpy["state"])
    if snapshot.rng_python is not None:
        random.setstate(snapshot.rng_python)
