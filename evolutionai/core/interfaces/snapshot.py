"""State store abstract base class -- capture/restore snapshots (plan §3.5)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch.optim import Optimizer


class StateStore(ABC):
    """Contract for capturing and restoring network + optimizer state.

    Plan §3.5 CONTRACT:
      If the architecture rebuilds, ``restore`` MUST rebuild the
      optimizer via ``optim_factory.build(net)`` and then load momentum.
      Passing ``load_optim=False`` together with a rebuilt architecture
      is INCONSISTENT and MUST raise ``RuntimeError``. Hence
      ``optim_factory`` is a REQUIRED parameter: no entanglement hiding.

    ``Network``, ``Snapshot`` and ``OptimizerFactory`` are forward
    references resolved by the composition root and by sibling interface
    modules. ``Optimizer`` is ``torch.optim.Optimizer``.
    """

    @abstractmethod
    def capture(self, net: Network, optim: Optimizer, scaler=None) -> Snapshot:
        raise NotImplementedError("StateStore.capture is a contract; impls live in higher layers.")

    @abstractmethod
    def restore(
        self,
        net: Network,
        optim: Optimizer,
        snap: Snapshot,
        scaler=None,
        *,
        optim_factory: OptimizerFactory,
        load_optim: bool = True,
    ) -> None:
        raise NotImplementedError("StateStore.restore is a contract; impls live in higher layers.")
