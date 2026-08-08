"""NaN-isolation gradient guard (plan section 3.6, invariant #4).

The primary shield is ``clip``: it is the NaN-safe gradient
normalisation step called by the train loop immediately before
``optimizer.step``. When any parameter's gradient contains NaN/Inf,
``clip`` zeroes the entire gradient vector and returns ``0.0`` so the
optimiser sees a finite step. ``check_forward`` is the forward
predicate the integration strategy uses to trigger candidate
apoptosis when an activation is non-finite.

A poisoned mutation therefore cannot leak non-finite values into
base weights: the moment any backward pass produces a non-finite
gradient, ``clip`` neutralises the entire gradient vector before the
optimiser applies it.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import Tensor
from torch.nn import Module

from evolutionai.core.interfaces.grad_guard import GradGuard


# Sentinel returned by ``NaNGuardImpl.clip`` when the accumulated
# gradient is non-finite. ``-1.0`` is chosen because the public
# contract says the return value is a non-negative grad-norm; callers
# compare ``clip_return < 0`` to detect a poisoned window without a
# separate boolean channel. The actual sentinel value is exposed as
# ``NaNGuardImpl.NONFINITE_SENTINEL`` for callers that prefer the
# explicit constant over a magic number.
_NONFINITE_SENTINEL: float = -1.0


class NaNGuardImpl(GradGuard):
    """NaN-isolation shield driven by ``clip``.

    ``clip`` is the canonical pre-step guard. ``check_forward`` is a
    pure tensor predicate used by integration strategies to trigger
    candidate apoptosis. The previous implementation registered a
    ``register_full_backward_hook`` that sanitised ``grad_output`` on
    the way out of a module; that hook did not touch the leaf
    parameter ``.grad`` tensors consumed by ``optimizer.step``, so it
    gave a false sense of safety. The contract here exposes the
    actually-working surface.
    """

    def __init__(self) -> None:
        self._attached: set[int] = set()

    def attach(self, module: Module) -> None:
        """Mark a module as guarded (no-op; ``clip`` is the real shield).

        Retained for API compatibility with ``GradGuard.attach`` so
        wiring can register which networks the guard tracks without
        installing an ineffective backward hook.
        """
        self._attached.add(id(module))

    def check_forward(self, x: Tensor) -> bool:
        return not bool(torch.isfinite(x).all().item())

    def clip(self, params: Iterable[Tensor], max_norm: float) -> float:
        params_list: list[Tensor] = []
        for p in params:
            if p.grad is not None:
                params_list.append(p)
        if not params_list:
            return 0.0

        # Accumulate everything on-device so a clean call performs a
        # SINGLE host materialisation. ``total_sq`` sums grad squares in
        # ``params_list`` order (byte-identical to the previous
        # sequential accumulation), and ``finite_all`` folds the
        # per-grad finiteness check into one device boolean -- this
        # removes the per-parameter host syncs that the old
        # ``if not torch.isfinite(grad).all()`` loop incurred.
        total_sq = torch.zeros((), dtype=torch.float32)
        finite_all: Tensor | None = None
        for p in params_list:
            grad = p.grad
            if grad is None:
                continue
            grad_finite = torch.isfinite(grad).all()
            finite_all = (
                grad_finite if finite_all is None else (finite_all & grad_finite)
            )
            total_sq = total_sq + torch.sum(grad.to(torch.float32) ** 2)

        # ``ok`` reproduces the original decision exactly: poisoned iff
        # any grad was non-finite OR the accumulated square-norm
        # overflowed to a non-finite value. ``total_norm`` is stacked
        # (a copy of the sqrt result, not a recomputation) alongside
        # ``ok`` so one ``.tolist()`` reads both back to the host.
        ok = finite_all & torch.isfinite(total_sq)
        total_norm_t = torch.sqrt(total_sq)
        ok_val, total_norm = torch.stack([ok.to(torch.float32), total_norm_t]).tolist()

        if ok_val < 0.5 or not math.isfinite(total_norm):
            for p in params_list:
                if p.grad is not None:
                    p.grad.zero_()
            return _NONFINITE_SENTINEL

        max_norm_f = float(max_norm)
        if total_norm <= max_norm_f:
            return total_norm
        scale = max_norm_f / (total_norm + 1e-6)
        for p in params_list:
            if p.grad is not None:
                p.grad.mul_(scale)
        return max_norm_f

    NONFINITE_SENTINEL: float = _NONFINITE_SENTINEL


NaNGuard = NaNGuardImpl


__all__ = ["NaNGuardImpl", "NaNGuard"]
