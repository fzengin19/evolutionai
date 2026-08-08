"""Precision policy helpers (plan section 3.6, invariant #10).

The bf16 path NEVER constructs ``torch.cuda.amp.GradScaler`` (bf16 has
enough dynamic range that loss scaling is harmful). The fp16 path
requires a scaler to prevent underflow in the backward pass. The fp32
path is the unaccelerated baseline.

The autocast dtype mapping is owned by ``evolutionai.runtime.precision``
(plan section 2 — layer 1 is the single source of truth for amp
dtype). This module wraps that mapping in a
``PrecisionContext``-typed helper for callers that already hold a
context object, and it owns the scaler policy.

This module holds the POLICY (which scaler is enabled for which
precision kind) but does NOT instantiate any concrete class. Wiring
(``evolutionai/orchestration/wiring.py``) is the sole composition
root and is the only place that constructs ``PrecisionContext`` and
``GradScaler`` instances. ``scaler_policy_for_kind`` returns a tuple
``(scaler_enabled, scaler_factory_callable)`` where the factory is
either ``None`` (BF16 / FP32) or a deferred callable that wraps
``torch.cuda.amp.GradScaler(enabled=True)`` for FP16.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from evolutionai.core.types.records import PrecisionKind
from evolutionai.runtime.precision import amp_dtype_for_name

if TYPE_CHECKING:
    from evolutionai.core.types.records import PrecisionContext


def autocast_dtype(ctx: PrecisionContext | None) -> torch.dtype | None:
    """Return the autocast dtype for the given precision context.

    ``None`` context (or FP32) returns ``None`` — no autocast wrap. BF16
    returns ``torch.bfloat16``; FP16 returns ``torch.float16``.
    """
    if ctx is None:
        return None
    return amp_dtype_for_name(ctx.kind.value)


def _fp16_scaler_ctor() -> object:
    """Return the FP16 GradScaler constructor (not an instance).

    Wiring is the sole caller; this helper exists so the
    ``GradScaler`` symbol is referenced (not invoked) in the policy
    layer. The actual call to its constructor lives in wiring.py.
    """
    import torch.cuda.amp as _amp

    return _amp.GradScaler


def scaler_policy_for_kind(kind: PrecisionKind) -> tuple[bool, Callable[[], object] | None]:
    """Return ``(scaler_enabled, factory)`` for the given precision kind.

    Invariant #10: bf16 returns ``(False, None)`` so ``GradScaler`` is
    never constructed. FP16 returns ``(True, deferred_factory)``; FP32
    returns ``(False, None)``.

    The returned factory is invoked ONCE by the composition root to
    produce a single ``GradScaler`` instance per ``PrecisionContext``.
    """
    if kind == PrecisionKind.BF16:
        return (False, None)
    if kind == PrecisionKind.FP16:
        return (True, _fp16_scaler_ctor)
    return (False, None)


__all__ = [
    "autocast_dtype",
    "scaler_policy_for_kind",
]
