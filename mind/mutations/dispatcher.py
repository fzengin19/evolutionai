"""Unified mutation dispatcher."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mind.mutations._classify import mutation_type, same_type_streak
from mind.mutations.atom_swap import (
    AtomSwap,
    apply_atom_swap,
    enumerate_actions as _enumerate_atom_swap,
)
from mind.mutations.duplication import (
    Duplicate,
    apply_duplicate,
    enumerate_actions as _enumerate_duplicate,
)
from mind.mutations.macro_depth import (
    DepthAdd,
    DepthRemove,
    apply_depth_add,
    apply_depth_remove,
    enumerate_actions as _enumerate_depth,
)
from mind.mutations.macro_width import (
    WidthGrow,
    apply_width_grow,
    enumerate_actions as _enumerate_width,
)
from mind.mutations.micro import (
    MicroMutation,
    apply_micro,
    enumerate_actions as _enumerate_micro,
)
from mind.mutations.topology import (
    TopologyMutation,
    apply_topology,
    enumerate_actions as _enumerate_topology,
)


@dataclass(frozen=True)
class MutationApplyResult:
    """Result of applying a mutation, plus optional deterministic metadata."""
    wrapped: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.wrapped, name)


def enumerate_all_actions(
    model,
    *,
    watchdog_blacklist: set[str] | None = None,
    signal_snapshot: Any | None = None,
) -> list[str]:
    """Names of every legal mutation against `model`'s current topology."""
    out: list[str] = []
    out.extend(a.action_name for a in _enumerate_atom_swap(model))   # bare
    out.extend(a.action_name for a in _enumerate_micro(model))       # "micro:..."
    out.extend(a.action_name for a in _enumerate_depth(model))       # "depth_add:" / "depth_remove:"
    out.extend(a.action_name for a in _enumerate_duplicate(model))   # "dup:"
    out.extend(a.action_name for a in _enumerate_topology(model, signal_snapshot=signal_snapshot))    # "topology:..."
    out.extend(a.action_name for a in _enumerate_width(model))       # "width:..."
    if watchdog_blacklist:
        out = [a for a in out if a not in watchdog_blacklist]
    return out


def apply(model, action_name: str, *, signal_snapshot: Any | None = None):
    """Dispatch `action_name` to the right mutator and apply.

    Returns either a MaskedBlock (atom/micro/depth_add/depth_remove/dup) or a
    MaskedCross (topology). The orchestrator handles either via the shared
    `step_mask` / `set_mask` interface — both MSG wrappers implement them.
    """
    if action_name.startswith("micro:"):
        return apply_micro(model, MicroMutation.parse(action_name))
    if action_name.startswith("depth_add:"):
        return apply_depth_add(model, DepthAdd.parse(action_name))
    if action_name.startswith("depth_remove:"):
        return apply_depth_remove(model, DepthRemove.parse(action_name))
    if action_name.startswith("dup:"):
        return apply_duplicate(model, Duplicate.parse(action_name))
    if action_name.startswith("topology:"):
        wrapped = apply_topology(model, TopologyMutation.parse(action_name), signal_snapshot=signal_snapshot)
        return wrapped
    if action_name.startswith("width:"):
        wrapped = apply_width_grow(model, WidthGrow.parse(action_name))
        return wrapped
    if action_name.startswith("atom:"):
        inner = action_name[len("atom:"):]
        return apply_atom_swap(model, AtomSwap.parse(inner))
    if ":" not in action_name:
        return apply_atom_swap(model, AtomSwap.parse(action_name))
    raise ValueError(f"unknown action prefix: {action_name!r}")


def apply_result(
    model,
    action_name: str,
    *,
    signal_snapshot: Any | None = None,
) -> MutationApplyResult:
    wrapped = apply(model, action_name, signal_snapshot=signal_snapshot)
    return MutationApplyResult(
        wrapped=wrapped,
        metadata=dict(getattr(wrapped, "mutation_metadata", {}) or {}),
    )


def absorb(
    model,
    wrapped,
    action_name: str,
    *,
    topology_prune_gate_threshold: float = 0.0,
) -> None:
    """COMMIT-time absorb: replace the MSG wrapper with its post-mutation form.

    Most block mutations (atom, micro, depth_add, dup) replace
    `model.blocks[i] = wrapped.new`. `depth_remove` deletes the slot from both
    `model.blocks` and `model.cross_connections` to keep them aligned.
    Topology mutations replace `model.cross_connections[i] = wrapped.new`.

    Locates the wrapper by object identity, robust against any index shifts.
    """
    if action_name.startswith("topology:"):
        wrapped = getattr(wrapped, "wrapped", wrapped)
        idx = None
        for i, cc in enumerate(model.cross_connections):
            if cc is wrapped:
                idx = i
                break
        if idx is None:
            raise ValueError("absorb: MaskedCross not found in model.cross_connections")
        model.cross_connections[idx] = wrapped.new
        if topology_prune_gate_threshold > 0.0:
            from mind.model.cross_layer import simplify_cross_connections

            simplify_cross_connections(
                model,
                gate_threshold=float(topology_prune_gate_threshold),
            )
        return

    idx = None
    wrapped = getattr(wrapped, "wrapped", wrapped)
    for i, blk in enumerate(model.blocks):
        if blk is wrapped:
            idx = i
            break
    if idx is None:
        raise ValueError("absorb: MaskedBlock not found in model.blocks")

    if action_name.startswith("depth_remove:"):
        del model.blocks[idx]
        # Keep cross_connections aligned (Faz 11) — drop the sibling slot too.
        if hasattr(model, "cross_connections") and idx < len(model.cross_connections):
            del model.cross_connections[idx]
        return
    # atom_swap / micro / depth_add / dup: replace MaskedBlock with its new branch.
    model.blocks[idx] = wrapped.new
