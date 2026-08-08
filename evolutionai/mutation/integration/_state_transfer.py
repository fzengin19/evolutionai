"""Default ``OptimizerStateTransfer`` for the integration strategies.

Lives in the integration layer (plan section 3 layer 2) so the
integration strategies can construct a default ``ZeroWarmupTransfer``
without importing from a higher layer (plan section 3.8-B layer
rule). ``CopyMomentumTransfer`` lives in
``evolutionai.training.optimizer`` because it is a composition-root
wiring candidate; only the fresh-state default is needed at the
integration strategy layer.
"""

from __future__ import annotations

import torch
from torch.nn import Module
from torch.optim import Optimizer

from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.optimizer import OptimizerStateTransfer
from evolutionai.core.types.descriptors import MutationHandle, MutationKind


class ZeroWarmupTransfer(OptimizerStateTransfer):
    """Register ``exp_avg`` = ``exp_avg_sq`` = 0 + ``step`` = 0 for the new params.

    Plan section A.7 B3 -- ``taze Lego -> ZeroWarmup default`` is the
    canonical warmup: the freshly-inserted block starts with zero
    Adam moments so the first step is a no-op, then training ramps
    the moments naturally. Without this call, the new params have
    no state entry and Adam's ``setdefault`` fills it lazily on the
    first ``step()`` -- which makes the first step itself a no-op
    (zero state -> zero update). The transfer call makes the
    first step the meaningful one.
    """

    def transfer(
        self, optim: Optimizer, net: Network, handle: MutationHandle
    ) -> None:
        if not isinstance(optim, Optimizer):
            return
        if handle.op != MutationKind.DEPTH_ADD:
            return
        for new_p in _trainable_params(handle.wrapped):
            target_state = optim.state.setdefault(new_p, {})
            target_state["exp_avg"] = torch.zeros_like(new_p)
            target_state["exp_avg_sq"] = torch.zeros_like(new_p)
            target_state["step"] = 0


def _trainable_params(m: Module) -> list:
    return [p for p in m.parameters() if p.requires_grad]
