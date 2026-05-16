"""Shared mutation-action parsing helpers."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Final


class MalformedActionError(ValueError):
    """Action string does not match the mutation taxonomy."""


MICRO_REGEX: Final = re.compile(r"^micro:(\d+)\.([^.]+)\.to_(.+)$")
ATOM_REGEX: Final = re.compile(r"^(?:atom:)?(\d+)\.([^.]+)\.([^.]+_to_[^.]+)$")
TOPOLOGY_REGEX: Final = re.compile(r"^topology:(\d+)\.(.+)$")
WIDTH_REGEX: Final = re.compile(r"^width:(\d+)\.([^.]+)\.h(\d+)_to_h(\d+)$")
DEPTH_PREFIXES: Final = ("depth_add:", "depth_remove:", "dup:")


def _action_family_inner(action: str | None, *, strict: bool) -> str | None:
    if action is None:
        return None
    try:
        if action.startswith("micro:"):
            m = MICRO_REGEX.match(action)
            if not m:
                raise MalformedActionError(f"micro action malformed: {action!r}")
            return f"micro.{m.group(2)}"
        if action.startswith("depth_add:"):
            return "depth_add"
        if action.startswith("depth_remove:"):
            return "depth_remove"
        if action.startswith("dup:"):
            return "dup"
        if action.startswith("topology:"):
            m = TOPOLOGY_REGEX.match(action)
            if not m:
                raise MalformedActionError(f"topology action malformed: {action!r}")
            op = m.group(2)
            if "_to_" in op:
                _, _, new = op.partition("_to_")
                if not new:
                    raise MalformedActionError(f"topology action malformed: {action!r}")
                return f"topology.{new}"
            return f"topology.{op}"
        if action.startswith("width:"):
            m = WIDTH_REGEX.match(action)
            if not m:
                raise MalformedActionError(f"width action malformed: {action!r}")
            return f"width.{m.group(2)}"

        m = ATOM_REGEX.match(action)
        if not m:
            raise MalformedActionError(f"atom action malformed: {action!r}")
        axis, swap = m.group(2), m.group(3)
        old, sep, new = swap.partition("_to_")
        if not sep or not old or not new:
            raise MalformedActionError(f"atom action malformed: {action!r}")
        return f"{axis}.{new}"
    except MalformedActionError:
        if strict:
            raise
        return None


@lru_cache(maxsize=4096)
def action_family(action: str | None) -> str | None:
    """Family parser for ranking paths that tolerate absent actions."""
    return _action_family_inner(action, strict=False)


@lru_cache(maxsize=4096)
def action_family_strict(action: str | None) -> str | None:
    """Strict family parser; malformed input raises MalformedActionError."""
    return _action_family_inner(action, strict=True)


@lru_cache(maxsize=4096)
def triage_family(action: str | None) -> str:
    """Coarse family key used for stage-1 survivor quotas."""
    if action is None:
        return "noop"
    if action.startswith("width:"):
        return "width"
    if action.startswith("topology:"):
        return "topology"
    if action.startswith(("depth_add:", "depth_remove:", "dup:")):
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


@lru_cache(maxsize=4096)
def inverse_action(action: str | None) -> str | None:
    """Logical inverse for exact same-layer discrete swaps."""
    if not action:
        return None
    if action.startswith("micro:"):
        return _inverse_micro(action)
    if action.startswith("topology:"):
        return _inverse_topology(action)
    if action.startswith(("depth_add:", "depth_remove:", "dup:", "width:")):
        return None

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
    m = MICRO_REGEX.match(action)
    if not m:
        return None
    layer, param, value = m.group(1), m.group(2), m.group(3)
    inv = _micro_inverse_value(param, value)
    if inv is None:
        return None
    return f"micro:{layer}.{param}.to_{inv}"


def _micro_inverse_value(param: str, value: str) -> str | None:
    try:
        value_f = float(value)
    except ValueError:
        return None
    if param in {"kerple_log_p_init", "kerple_log_r_init"}:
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
