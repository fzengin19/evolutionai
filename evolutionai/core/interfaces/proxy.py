"""Zero-cost proxy abstract base class (DEFERRED to Phase 13, plan §3.5/§3.8)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor


class ZeroCostProxy(ABC):
    """Contract for a zero-cost proxy scoring a network on a data batch.

    Deferred to Phase 13. A static zero-cost proxy is a NO-GO in this
    project (see plan §3.8 ABC-skip rule and the SOTA bakeoff notes);
    the contract is recorded here for completeness only so that a future
    dynamic proxy can implement it without touching the layer boundary.
    ``Network`` is a forward reference resolved by a sibling interface
    module. ``Tensor`` is ``torch.Tensor``.
    """

    @abstractmethod
    def score(self, net: Network, data_batch: Tensor) -> float:
        raise NotImplementedError("ZeroCostProxy.score is deferred to Phase 13 (plan §3.8).")
