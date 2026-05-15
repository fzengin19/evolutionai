"""A2/A3 macro-depth mutations — function-preserving ADD / REMOVE of a layer.

Master plan §6 L3 (`+1 layer` ADD, `-1 layer` REMOVE).

Function-preserving via MSG-zırh + `IdentityBlock`:

  A2 ADD (`depth_add:after=<i>`) — insert a new Block right after layer `i`.
    Wrapped as ``MaskedBlock(base=IdentityBlock(), new=NewBlock)``.
    mask=0 → forward returns `x` (the slot is a no-op).
    mask=1 → forward returns NewBlock(x). MSG ramp blends smoothly.
    On COMMIT: `absorb` replaces the wrapper with `new`, raising
    `n_layers` by 1.

  A3 REMOVE (`depth_remove:layer=<i>`) — wrap an existing layer for deletion.
    Wrapped as ``MaskedBlock(base=existing_block, new=IdentityBlock())``.
    mask=0 → forward returns existing_block(x) (full pre-mutation behavior).
    mask=1 → forward returns `x` (layer effectively gone). MSG ramp blends.
    On COMMIT: `absorb` *deletes* the wrapper from the list, dropping
    `n_layers` by 1. (Dispatcher recognizes the `depth_remove:` prefix.)

Layer-count limits enforced at `enumerate_actions`:
  - ADD blocked when `n_layers >= MAX_LAYERS`.
  - REMOVE blocked when `n_layers <= MIN_LAYERS`.
"""
from __future__ import annotations

from dataclasses import dataclass

from mind.model.block import Block
from mind.model.cross_layer import NoCrossConnection
from mind.model.masked_block import MaskedBlock
from mind.mutations._shape import first_param_device, infer_block_shape
from mind.mutations.identity import IdentityBlock
from mind.mutations.warm_init import warm_init


MIN_LAYERS: int = 2
MAX_LAYERS: int = 8


# ---------------------------------------------------------------------------
# ADD
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DepthAdd:
    """Insert a new Block after layer `after_idx` (so new layer goes at after_idx+1)."""
    after_idx: int

    @property
    def action_name(self) -> str:
        return f"depth_add:after={self.after_idx}"

    @classmethod
    def parse(cls, action_name: str) -> "DepthAdd":
        if not action_name.startswith("depth_add:"):
            raise ValueError(f"not a depth_add action: {action_name!r}")
        body = action_name[len("depth_add:"):]
        key, _, val = body.partition("=")
        if key != "after":
            raise ValueError(f"malformed depth_add action: {action_name!r}")
        return cls(after_idx=int(val))


def enumerate_depth_adds(model) -> list[DepthAdd]:
    """All legal ADD actions; empty when already at MAX_LAYERS."""
    if len(model.blocks) >= MAX_LAYERS:
        return []
    # Insert after each existing layer (n_layers actions).
    return [DepthAdd(after_idx=i) for i in range(len(model.blocks))]


def apply_depth_add(model, action: DepthAdd) -> MaskedBlock:
    """Insert ``MaskedBlock(IdentityBlock, NewBlock)`` after `after_idx`.

    `NewBlock` copies its `kuark_config` from the source layer (the one being
    extended after) so the new layer is "another of the same type" — natural
    initialization for the duplication-after-success pattern. After warm-init
    its params are seeded from the source layer; the MSG ramp then trains
    the new copy as itself.
    """
    if len(model.blocks) >= MAX_LAYERS:
        raise ValueError(f"already at MAX_LAYERS={MAX_LAYERS}")
    src = model.blocks[action.after_idx]
    if isinstance(src, MaskedBlock):
        raise ValueError(
            f"Source layer {action.after_idx} is wrapped in MaskedBlock; "
            f"only one mutation is active per slot at a time."
        )
    if not isinstance(src, Block):
        raise TypeError(
            f"Expected layer {action.after_idx} to be a Block, "
            f"got {type(src).__name__}"
        )

    cfg = dict(src.kuark_config)
    inferred = infer_block_shape(src, model)
    # Note: `n_layers_hint` is taken from the *current* depth. DeepNorm beta
    # scaling depends on this; pre-existing layers keep their stale hint after
    # ADD until next checkpoint reload. Acceptable for probe-scale; flagged
    # for Faz 12 atomic-grow.
    new_block = Block(
        dim=inferred["dim"],
        n_heads=inferred["n_heads"],
        head_dim=inferred["head_dim"],
        ffn_hidden=inferred["ffn_hidden"],
        max_seq_len=inferred["max_seq_len"],
        position_kind=cfg["position"],
        attention_kind=cfg["attention"],
        ffn_kind=cfg["ffn"],
        norm_kind=cfg["norm"],
        cross_layer_kind=cfg.get("cross_layer", "none"),
        n_layers_hint=inferred["n_layers_hint"] + 1,
    ).to(first_param_device(src))
    warm_init(src, new_block)

    wrapped = MaskedBlock(base=IdentityBlock(), new=new_block)
    insert_at = action.after_idx + 1
    model.blocks.insert(insert_at, wrapped)
    # Keep cross_connections aligned (Faz 11): every block has a sibling slot.
    if hasattr(model, "cross_connections"):
        model.cross_connections.insert(insert_at, NoCrossConnection())
    return wrapped


# ---------------------------------------------------------------------------
# REMOVE
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DepthRemove:
    """Wrap layer `layer_idx` for deletion via MSG ramp to IdentityBlock."""
    layer_idx: int

    @property
    def action_name(self) -> str:
        return f"depth_remove:layer={self.layer_idx}"

    @classmethod
    def parse(cls, action_name: str) -> "DepthRemove":
        if not action_name.startswith("depth_remove:"):
            raise ValueError(f"not a depth_remove action: {action_name!r}")
        body = action_name[len("depth_remove:"):]
        key, _, val = body.partition("=")
        if key != "layer":
            raise ValueError(f"malformed depth_remove action: {action_name!r}")
        return cls(layer_idx=int(val))


def enumerate_depth_removes(model) -> list[DepthRemove]:
    """All legal REMOVE actions; empty when at MIN_LAYERS."""
    if len(model.blocks) <= MIN_LAYERS:
        return []
    return [DepthRemove(layer_idx=i) for i in range(len(model.blocks))]


def apply_depth_remove(model, action: DepthRemove) -> MaskedBlock:
    """Wrap layer `layer_idx` as ``MaskedBlock(existing, IdentityBlock())``.

    On COMMIT the dispatcher's `absorb` recognizes the `depth_remove:` prefix
    and *deletes* the wrapper from `model.blocks`, removing the layer.
    """
    if len(model.blocks) <= MIN_LAYERS:
        raise ValueError(f"already at MIN_LAYERS={MIN_LAYERS}")
    src = model.blocks[action.layer_idx]
    if isinstance(src, MaskedBlock):
        raise ValueError(
            f"Layer {action.layer_idx} is already wrapped in MaskedBlock."
        )
    if not isinstance(src, Block):
        raise TypeError(
            f"Expected layer {action.layer_idx} to be a Block, "
            f"got {type(src).__name__}"
        )
    wrapped = MaskedBlock(base=src, new=IdentityBlock())
    model.blocks[action.layer_idx] = wrapped
    return wrapped


# ---------------------------------------------------------------------------
# Unified enumeration (used by dispatcher)
# ---------------------------------------------------------------------------


def enumerate_actions(model) -> list[DepthAdd | DepthRemove]:
    """Both ADD and REMOVE actions, layer-count limits applied."""
    out: list[DepthAdd | DepthRemove] = []
    out.extend(enumerate_depth_adds(model))
    out.extend(enumerate_depth_removes(model))
    return out
