"""ExitGate -- bounded gated recurrence for Lego blocks (Phase 9c).

A docked Lego with ``exit_gate=True`` runs its inner Block stack
``exit_gate_max_iters - 1`` extra times and blends each next-pass
hidden into the running hidden via a learned scalar:

    h_0 = inner_stack(x)
    h_t = (1 - alpha_t) * h_{t-1} + alpha_t * inner_stack(h_{t-1})
    for t in [0, exit_gate_max_iters - 1)

The blend scalars ``alpha_t`` are stored as a single ``nn.Parameter``
of shape ``(exit_gate_max_iters - 1,)`` zero-initialised so the
init-time output is exactly ``inner_stack(x)`` -- the function-
preserving insertion machine proven in 9a (test B in Phase 9a).

The recurrence is fixed-iteration; this is NOT ACT/ponder-style
dynamic halting. ``exit_gate_max_iters`` is part of the LegoSpec and
serialised into the ArchitectureRecord payload so the recurrence
configuration round-trips with the rest of the spec.

Scope:
- The inner Block stack MUST be pure-functional (state-free): calling
  ``inner_stack(h)`` twice in a row on the same ``h`` must produce
  byte-identical output, otherwise the recurrence would leak state
  between iterations. This invariant is guarded by a real-flow test
  (``test_inner_stack_is_pure_functional`` in Phase 9c's test file).
- The ExitGate does NOT carry its own mask ramp: the parent
  ``MaskedBlock`` mask already ramps the whole Lego, and a second
  ramp inside the Lego would desynchronise the blending.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["ExitGate"]


class ExitGate(nn.Module):
    """Bounded gated recurrence over a shared-weight inner stack.

    Attributes:
        max_iters: Number of inner-stack passes inside the Lego.
            ``1`` disables the loop (single pass, equivalent to
            ``exit_gate=False``); ``2`` (the default) means one extra
            pass. Plain Python attribute (NOT a buffer) so it does
            not enter ``state_dict()`` -- changing it at runtime is a
            hyperparameter change, not a weight change.
        alpha: ``nn.Parameter`` of shape ``(max_iters - 1,)``,
            zero-initialised. ``alpha[t]`` is the blend weight at
            recurrence step ``t``.
    """

    max_iters: int
    alpha: nn.Parameter

    def __init__(self, dim: int, *, max_iters: int = 2) -> None:
        super().__init__()
        if max_iters < 1:
            raise ValueError(f"ExitGate max_iters must be >= 1; got {max_iters}")
        self.dim = int(dim)
        self.max_iters = int(max_iters)
        n_blend = max(0, self.max_iters - 1)
        # Plain zero (no sigmoid wrapper): raw zero keeps init-time
        # output byte-exact equal to a single inner pass. A sigmoid
        # gate would init at 0.5 and break the function-preserving
        # contract (test B).
        self.alpha = nn.Parameter(torch.zeros(n_blend))

    def run(self, inner_stack_fn, x: Tensor) -> Tensor:
        """Apply the bounded gated recurrence.

        ``inner_stack_fn(h)`` is called ``self.max_iters`` times; the
        weights are shared across all calls. The blend scalars live
        on ``self.alpha`` and receive gradient during
        ``backward()``.
        """
        h = inner_stack_fn(x)
        if self.max_iters <= 1 or self.alpha.numel() == 0:
            return h
        for step in range(self.max_iters - 1):
            h_next = inner_stack_fn(h)
            # STRAIGHT-THROUGH clamp of the blend weight to [0, 1]. Forward is the
            # clamped (bounded, genuine convex-gate) value, so a drifting alpha cannot
            # make the recurrence extrapolate / explode. Backward passes the gradient
            # THROUGH (identity), so a raw alpha driven NEGATIVE can still RECOVER:
            # a plain clamp has zero gradient below 0, freezing alpha at a negative
            # value with the gate stuck off forever. Init is still function-preserving
            # (alpha zero-inited -> forward 0 -> h_t == h_{t-1}, byte-exact single
            # inner pass) and the gradient is live from the very first step.
            raw = self.alpha[step]
            a = raw + (raw.clamp(0.0, 1.0) - raw).detach()
            h = (1.0 - a) * h + a * h_next
        return h

    def extra_repr(self) -> str:
        return f"dim={self.dim}, max_iters={self.max_iters}, n_alpha={self.alpha.numel()}"