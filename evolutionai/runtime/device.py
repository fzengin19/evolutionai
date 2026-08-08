"""Single source of truth for the compute device.

Every module that needs to know "where do tensors live" calls into
this file. There is exactly one decision point so a stray CPU
fallback in an inner loop cannot silently downgrade a GPU run.

Resolution order for :func:`resolve_device`:

1. Explicit ``prefer`` argument (always honoured).
2. ``EVOL_DEVICE`` environment variable (``"cuda"``, ``"cpu"``,
   or a torch device index like ``"cuda:0"``).
3. CUDA availability via :func:`torch.cuda.is_available`.

The cached accessor :func:`default_device` stores the result of
:func:`resolve_device` so repeated calls do not re-query CUDA
availability. The cache is cleared by :func:`reset_default_device`,
which tests use to switch contexts.

Per plan section 3.8 (composition root), this layer-1 module never
imports from layer >= 2. The helper :func:`to_device` is a thin
wrapper around :meth:`torch.Tensor.to` / :meth:`torch.nn.Module.to`
that does not allocate a new tensor when ``obj`` already lives on
the target device.
"""

from __future__ import annotations

import os
from typing import Any

import torch

__all__ = ["resolve_device", "default_device", "reset_default_device", "to_device"]


_SUPPORTED_PREFER = frozenset({"auto", "cuda", "cpu", "cuda:0"})


_cached_device: torch.device | None = None


def resolve_device(prefer: str = "auto") -> torch.device:
    """Resolve a :class:`torch.device` from preference, env, and CUDA probe.

    Parameters
    ----------
    prefer:
        ``"auto"`` honours the ``EVOL_DEVICE`` environment variable
        when set and otherwise probes CUDA. ``"cuda"`` and
        ``"cpu"`` force the corresponding device. ``"cuda:0"`` is
        accepted as a torch device string and routed through the
        CUDA-availability gate.
    """
    if prefer not in _SUPPORTED_PREFER:
        raise ValueError(
            f"unsupported prefer={prefer!r}; expected one of {sorted(_SUPPORTED_PREFER)}"
        )

    env_override = os.environ.get("EVOL_DEVICE")
    if env_override:
        chosen = env_override.strip().lower()
    elif prefer == "auto":
        chosen = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        chosen = prefer

    if chosen.startswith("cuda") and not torch.cuda.is_available():
        # ``chosen`` is only ``cuda`` here when it was EXPLICITLY forced (via
        # ``EVOL_DEVICE`` or ``prefer``); the ``auto`` path already picks ``cpu``
        # when CUDA is absent. Refuse to silently downgrade a forced-GPU run to
        # CPU (H4 / the project's "no silent CPU" rule -- this module exists to
        # enforce exactly that).
        raise RuntimeError(
            f"resolve_device: {chosen!r} requested (prefer={prefer!r}, "
            f"EVOL_DEVICE={env_override!r}) but CUDA is not available. Refusing "
            "to silently fall back to CPU -- set EVOL_DEVICE=cpu (or "
            "prefer='cpu') to run on CPU intentionally."
        )

    return torch.device(chosen)


def default_device() -> torch.device:
    """Return the cached global device, resolving it on the first call."""
    global _cached_device
    if _cached_device is None:
        _cached_device = resolve_device()
    return _cached_device


def reset_default_device() -> None:
    """Clear the :func:`default_device` cache. Test helper."""
    global _cached_device
    _cached_device = None


def to_device(obj: Any, device: torch.device | str | None = None) -> Any:
    """Move ``obj`` (Tensor / Module / nested containers) to ``device``.

    When ``device`` is ``None``, the value of :func:`default_device`
    is used. The helper short-circuits when ``obj`` already lives
    on the target device, so repeated calls are cheap.
    """
    target = torch.device(device) if device is not None else default_device()
    if isinstance(obj, torch.Tensor):
        if obj.device == target:
            return obj
        return obj.to(target)
    if isinstance(obj, torch.nn.Module):
        return obj.to(target)
    if isinstance(obj, dict):
        return {key: to_device(value, target) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        moved = [to_device(value, target) for value in obj]
        return type(obj)(moved) if isinstance(obj, tuple) else moved
    return obj