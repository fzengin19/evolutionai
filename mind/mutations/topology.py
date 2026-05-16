"""A8 Topology mutation — swap the cross-connection slot on one layer (Faz 11).

Each MindModel layer `i` has a paired cross-connection at
`model.cross_connections[i]` that runs **before** `model.blocks[i].forward`.
The cross-connection's `kuark_kind` lives in
`("none", "single_skip", "multi_skip", "hyper")`. A topology mutation flips
exactly one (layer, old_kind, new_kind) triple, MSG-wrapped:

  apply →  cross_connections[i] = MaskedCross(base=old, new=build(new_kind))

At mask=0 the wrapper returns `old(x, prior)` byte-exact (existing behavior).
The new variant has gates initialised to 0 so even at mask=1, mid-probe, the
swap is function-preserving until gradient warms the gates. MSG ramps over
the probe; absorb replaces the wrapper with `wrapper.new`.

Action namespace:
  ``topology:<layer_idx>.<old_kind>_to_<new_kind>``
e.g. ``topology:1.none_to_single_skip``.
"""
from __future__ import annotations

from dataclasses import dataclass

from mind.model.cross_layer import (
    CROSS_LAYER_OPTIONS,
    NoCrossConnection,
    build_cross_connection,
)
from mind.model.masked_cross import MaskedCross


@dataclass(frozen=True)
class TopologyMutation:
    layer_idx: int
    old_kind: str
    new_kind: str

    @property
    def action_name(self) -> str:
        return f"topology:{self.layer_idx}.{self.old_kind}_to_{self.new_kind}"

    @classmethod
    def parse(cls, action_name: str) -> "TopologyMutation":
        if not action_name.startswith("topology:"):
            raise ValueError(f"not a topology action: {action_name!r}")
        body = action_name[len("topology:"):]
        head, _, swap = body.partition(".")
        old, _, new = swap.partition("_to_")
        if not head or not old or not new:
            raise ValueError(f"malformed topology action: {action_name!r}")
        return cls(layer_idx=int(head), old_kind=old, new_kind=new)


def _current_kind(module) -> str:
    """Read the cross_layer kind from a module, even if MaskedCross-wrapped."""
    if isinstance(module, MaskedCross):
        return getattr(module.new, "kuark_kind", "unknown")
    return getattr(module, "kuark_kind", "unknown")


def enumerate_actions(model, signal_snapshot=None) -> list[TopologyMutation]:
    """All legal topology swaps against the model's current cross-connections.

    Skips layers that are already wrapped in MaskedCross (only one active
    mutation per slot at a time, like atom_swap). Skips self-swaps.
    """
    if not hasattr(model, "cross_connections"):
        return []
    out: list[TopologyMutation] = []
    for i, cc in enumerate(model.cross_connections):
        if isinstance(cc, MaskedCross):
            continue
        current = _current_kind(cc)
        for opt in CROSS_LAYER_OPTIONS:
            if opt == current:
                continue
            out.append(TopologyMutation(layer_idx=i, old_kind=current, new_kind=opt))
    if signal_snapshot is not None:
        try:
            from mind.signals.candidates import topology_target_candidates
            targets = topology_target_candidates(signal_snapshot, top_k=len(model.cross_connections))
            rank = {layer: idx for idx, layer in enumerate(targets)}
            out.sort(key=lambda a: (rank.get(a.layer_idx, 10_000 + a.layer_idx), a.layer_idx, a.new_kind))
        except Exception:
            pass
    return out


def apply_topology(model, action: TopologyMutation, signal_snapshot=None) -> MaskedCross:
    """Wrap `model.cross_connections[action.layer_idx]` with MSG."""
    if not hasattr(model, "cross_connections"):
        raise AttributeError("model has no cross_connections list")
    if action.layer_idx < 0 or action.layer_idx >= len(model.cross_connections):
        raise ValueError(f"layer_idx {action.layer_idx} out of range")

    current = model.cross_connections[action.layer_idx]
    if isinstance(current, MaskedCross):
        raise ValueError(
            f"cross_connections[{action.layer_idx}] is already wrapped in MaskedCross"
        )

    actual_kind = _current_kind(current)
    if actual_kind != action.old_kind:
        raise ValueError(
            f"topology mismatch on layer {action.layer_idx}: "
            f"expected old={action.old_kind!r}, model has {actual_kind!r}"
        )

    dim = int(getattr(model, "dim", 0))
    new_module = build_cross_connection(
        action.new_kind,
        dim=dim,
        layer_idx=action.layer_idx,
        signal_snapshot=signal_snapshot,
    )
    # Move to the same device as any existing parameter on the model.
    device = _device_hint(model)
    if device is not None:
        new_module = new_module.to(device)

    wrapped = MaskedCross(base=current, new=new_module)
    selected_depths = list(getattr(new_module, "depths", ()))
    wrapped.mutation_metadata = {
        "target_layer": action.layer_idx,
        "source_layers": [action.layer_idx - d for d in selected_depths if action.layer_idx - d >= 0],
        "selected_depths": selected_depths,
    }
    model.cross_connections[action.layer_idx] = wrapped
    return wrapped


def _device_hint(model):
    for p in model.parameters():
        return p.device
    return None
