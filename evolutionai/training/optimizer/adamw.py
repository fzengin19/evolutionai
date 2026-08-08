from __future__ import annotations

from torch.optim import AdamW as _AdamW
from torch.optim import Optimizer

from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.optimizer import OptimizerFactory


class AdamWFactory(OptimizerFactory):
    def build(
        self,
        net: Network,
        lr: float,
        *,
        new_params: set | None = None,
        weight_decay: float = 0.0,
    ) -> Optimizer:
        if new_params is None or len(new_params) == 0:
            return _AdamW([
                {"params": list(net.parameters()), "lr": lr,
                 "weight_decay": weight_decay, "group_tag": "old"}
            ])
        # ``new_params`` may be a set of ``id(p)`` ints (the island-seam
        # contract used by ``_refresh_optimizer`` / NorMuon) OR a set of
        # Parameter objects (older callers/tests). Normalise to id-ints. The
        # old ``{id(q) for q in new_params}`` re-took id() of the id-INTS when
        # an int-set was passed, so ``new`` was always empty and the base was
        # never frozen on the AdamW path (H3).
        new_ids = {q if isinstance(q, int) else id(q) for q in new_params}
        old = [p for p in net.parameters() if id(p) not in new_ids]
        new = [p for p in net.parameters() if id(p) in new_ids]
        return _AdamW(
            [
                {"params": old, "lr": lr, "weight_decay": weight_decay,
                 "group_tag": "old"},
                {"params": new, "lr": lr, "weight_decay": weight_decay,
                 "group_tag": "new"},
            ]
        )
