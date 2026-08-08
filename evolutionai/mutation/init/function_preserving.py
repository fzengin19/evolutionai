"""Function-preserving init for newly-inserted blocks (plan §3.3, §3.4).

A new block wrapped in ``MaskedBlock`` and initialised with this
strategy contributes zero residual to the parent network at insertion
time. The wrapper's forward stays byte-exact identical to the wrapped
block's forward — the mask is a metadata channel consumed later by
integration strategies (mask ramp, frozen warmup) and never enters
the residual stream itself (plan §2 line 215: ``mask=0 → base
byte-exact, forward(x)``).

Function preservation is achieved by zero-initialising every
``nn.Linear`` (weight and bias) inside the new block, so
``block(x) = x + 0 + 0 = x`` at insertion time. The block learns a
non-identity residual through normal gradient updates; an integration
strategy can later consume the wrapper's ``_mask`` to gate the ramp
schedule. This is the plan §3.4 / §5.0 invariant #2 contract: a
newly inserted block contributes zero residual at insertion time so
the parent's forward is byte-exact identical to the pre-insertion pass.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from evolutionai.core.interfaces.mutation import InitStrategy

__all__ = ["FunctionPreservingInit"]


class FunctionPreservingInit(InitStrategy):
    """Zero-initialise every ``nn.Linear`` in the new block (plan §3.4).

    Recursively walks ``new_module`` and zeros weight + bias of every
    ``nn.Linear`` submodule. Non-Linear parameters (LayerNorm gain,
    embedding tables, RoPE buffers) are left at their default values
    because they do not contribute to the residual stream at
    forward time — only the Linear projections do.

    With this init the wrapped block computes::

        h = attention(norm(x, position), position)   # Linear weights zeroed
        x = x + h                                    # contribution = 0
        x = x + ffn(norm(x, position))               # contribution = 0
        return x                                      # = identity

    so the parent's forward is byte-exact identical to the pre-
    insertion pass (plan §5.0 invariant #2).
    """

    def init(self, new_module: nn.Module, *, context: object) -> None:
        """Zero every Linear weight and bias in ``new_module`` (recursive)."""
        zeroed_count = 0
        for module in new_module.modules():
            if isinstance(module, nn.Linear):
                with torch.no_grad():
                    module.weight.zero_()
                    if module.bias is not None:
                        module.bias.zero_()
                zeroed_count += 1
        if zeroed_count == 0:
            raise TypeError(
                f"FunctionPreservingInit cannot initialise {type(new_module).__name__}; "
                "expected an nn.Module that contains at least one nn.Linear"
            )
