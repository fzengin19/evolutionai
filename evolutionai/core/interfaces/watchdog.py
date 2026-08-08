"""Watchdog abstract base class -- post-commit regression guard (plan §3.5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable


class Watchdog(ABC):
    """Contract for the post-commit watchdog.

    After a commit, run validation for ``budget`` steps; if regression
    exceeds the threshold, restore the last good checkpoint and report
    the rollback. Concrete watchdogs live in higher layers (plan §3.5).
    ``Network``, ``CheckpointStore`` and ``WatchdogReport`` are forward
    references resolved by the composition root and by sibling interface
    modules.
    """

    @abstractmethod
    def monitor(
        self,
        net: Network,
        *,
        checkpoint: CheckpointStore,
        eval_fn: Callable[[Network], float],
        budget: int,
    ) -> WatchdogReport:
        raise NotImplementedError("Watchdog.monitor is a contract; impls live in higher layers.")
