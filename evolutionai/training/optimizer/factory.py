from __future__ import annotations

from torch.optim import Optimizer

from evolutionai.core.interfaces.model import Network
from evolutionai.core.types.records import OptimizerKind
from evolutionai.training.optimizer.adamw import AdamWFactory as _AdamWFactory
from evolutionai.training.optimizer.normuon import NormuonFactory as _NormuonFactory


class OptimizerKindDispatch:
    def __init__(self, adamw=None, normuon=None) -> None:
        self._adamw = adamw if adamw is not None else _AdamWFactory()
        self._normuon = normuon if normuon is not None else _NormuonFactory()

    def build(
        self,
        kind: OptimizerKind,
        net: Network,
        lr: float,
        *,
        new_params: set | None = None,
    ) -> Optimizer:
        if kind == OptimizerKind.ADAMW:
            return self._adamw.build(net, lr, new_params=new_params)
        if kind == OptimizerKind.NORMUON:
            return self._normuon.build(net, lr, new_params=new_params)
        raise ValueError(f"Unknown OptimizerKind: {kind}")
