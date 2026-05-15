"""Shared mutation-action parsing helpers.

Action names are produced by the mutation dispatchers and consumed by
sampling, triage, tournament scoring, and engine bookkeeping. Keeping this
logic in one place prevents those modules from drifting into subtly different
family definitions.
"""
from __future__ import annotations


def action_family(action: str | None) -> str | None:
    """Canonical fine-grained family key for scoring and sampling memory."""
    if not action:
        return None
    if action.startswith("micro:"):
        rest = action[len("micro:"):]
        try:
            _, param, _ = rest.split(".", 2)
        except ValueError:
            return None
        return f"micro.{param}"
    if action.startswith("depth_add:"):
        return "depth_add"
    if action.startswith("depth_remove:"):
        return "depth_remove"
    if action.startswith("dup:"):
        return "dup"
    if action.startswith("topology:"):
        body = action[len("topology:"):]
        _, _, swap = body.partition(".")
        _, _, new = swap.partition("_to_")
        return f"topology.{new}" if new else None
    if action.startswith("width:"):
        body = action[len("width:"):]
        parts = body.split(".", 2)
        if len(parts) < 2:
            return None
        return f"width.{parts[1]}"

    body = action[len("atom:"):] if action.startswith("atom:") else action
    try:
        _, axis, swap = body.split(".")
    except ValueError:
        return None
    _, _, new = swap.partition("_to_")
    return f"{axis}.{new}" if new else None


def triage_family(action: str | None) -> str:
    """Coarse family key used for stage-1 survivor quotas."""
    if action is None:
        return "noop"
    if action.startswith("width:"):
        return "width"
    if action.startswith("topology:"):
        return "topology"
    if action.startswith("depth_add") or action.startswith("depth_remove") or action.startswith("dup:"):
        return "depth"
    if action.startswith("micro:"):
        return "micro"
    if ".ffn." in action:
        return "ffn_act"
    if ".attention." in action:
        return "attn_act"
    if ".position." in action:
        return "position"
    if ".norm." in action:
        return "norm"
    return "other"


def inverse_action(action: str | None) -> str | None:
    """Logical inverse action for exact same-layer swaps, when unambiguous."""
    if not action:
        return None
    if action.startswith("micro:"):
        return _inverse_micro(action)
    if action.startswith("topology:"):
        return _inverse_topology(action)

    prefix = ""
    body = action
    if action.startswith("atom:"):
        prefix = "atom:"
        body = action[len("atom:"):]

    try:
        layer, axis, swap = body.split(".")
    except ValueError:
        return None
    old, sep, new = swap.partition("_to_")
    if not sep or not old or not new:
        return None
    if axis != "ffn":
        return None
    return f"{prefix}{layer}.{axis}.{new}_to_{old}"


def _inverse_topology(action: str) -> str | None:
    body = action[len("topology:"):]
    try:
        layer, swap = body.split(".", 1)
    except ValueError:
        return None
    old, sep, new = swap.partition("_to_")
    if not sep or not old or not new:
        return None
    return f"topology:{layer}.{new}_to_{old}"


def _inverse_micro(action: str) -> str | None:
    rest = action[len("micro:"):]
    try:
        layer, param, swap = rest.split(".", 2)
    except ValueError:
        return None
    if not swap.startswith("to_"):
        return None
    value = swap[len("to_"):]
    inverse_value = _micro_inverse_value(param, value)
    if inverse_value is None:
        return None
    return f"micro:{layer}.{param}.to_{inverse_value}"


def _micro_inverse_value(param: str, value: str) -> str | None:
    try:
        value_f = float(value)
    except ValueError:
        return None
    if param.startswith("kerple_"):
        if value_f == -1.0:
            return "1"
        if value_f == 1.0:
            return "-1"
    if param == "rope_base_freq":
        if value_f == 5000.0:
            return "20000"
        if value_f == 20000.0:
            return "5000"
    return None
