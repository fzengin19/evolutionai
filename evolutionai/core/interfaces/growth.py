"""Growth layer abstract contracts (plan section A.1, A.3 Phase 10).

The single source of truth for the long-horizon evolutionary
controller. Previously the ``GrowthController`` ABC lived in
``evolutionai/core/interfaces/trainer.py`` alongside the
``TrainLoop`` -- that placement was an early Phase-0 stub. Phase
10 supersedes it here: ``growth.py`` is the canonical home; the
old ``trainer.py`` stub is removed (no re-export shim) so future
audit scripts cannot flag the duplicate.

Concrete implementations of these contracts live under
``evolutionai/growth/``. The only composition-root instantiation
that wires them up is ``evolutionai/orchestration/wiring.py``.

Phase 10a contract surface (this phase):
  - ``GrowthController.run(stop_flag) -> GrowthReport``
  - ``FreezeController`` -- minimal placeholder for Phase 10d
    (LR-free optimizer wiring). NOT instantiated in 10a.
  - ``SaturationDetector.should_grow(history) -> bool`` -- minimal
    placeholder (trivial step-budget trigger); the real
    val-loss-plateau detector lands in Phase 10b.
  - ``ConsolidationSampler`` -- minimal placeholder for Phase 10c
    (periodic top-N consolidation); NOT instantiated in 10a.

The 10a wiring only uses ``GrowthController`` and ``SaturationDetector``
plus the existing primitives (``TrainLoop`` / ``StateStoreImpl`` /
``MaskRampIntegration`` / ``AdamWFactory``); the rest of the
contracts are present for forward-compatibility with 10b/10c.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class GrowthReport:
    """Outcome of a ``GrowthController.run`` invocation.

    Attributes:
        rounds: number of train / detect / grow cycles the controller
            completed before ``stop_flag`` returned True.
        final_block_count: ``len(net.blocks)`` at run termination.
        commits: number of successful growths (dock + integrate +
            trainable_island frozen; the post-grow val_loss
            satisfied the detector).
        rollbacks: number of growths that were rolled back (e.g. the
            function-preserving identity at mask=0 failed -- the
            structural-delete contract requires the live network
            return to its pre-grow state byte-exactly).
        final_loss: last ``val_loss`` the controller observed
            (``float('nan')`` if the loop never ran a step).
    """

    rounds: int
    final_block_count: int
    commits: int
    rollbacks: int
    final_loss: float


class GrowthController(ABC):
    """Top-level growth cycle contract (plan section A.1 + A.3 Phase 10).

    Drives the repeating cycle: train -> detect -> dock -> integrate ->
    repeat. Owns NO per-step training logic -- the inner segment
    calls an injected ``TrainLoop.run_segment`` (plan section 3.7
    ownership rule). The growth outcome for each round is
    decided by the injected ``SaturationDetector``; failed growths
    are rolled back via the injected ``StateStore``.
    """

    @abstractmethod
    def run(
        self,
        *,
        stop_flag: Callable[[], bool],
    ) -> GrowthReport:
        raise NotImplementedError("GrowthController.run is a contract")


class FreezeController(ABC):
    """Per-Lego freeze-cycle contract (plan section A.1).

    Decides WHICH parameters are currently in the frozen set
    (``is_frozen(pid)``) and advances the freeze / thaw / consolidate
    cycle (``step()``). Phase 10d wires the real LR-free optimiser
    that consumes ``is_frozen``; Phase 10b ships a
    ``PeriodicUnfreezeController`` that flips the frozen set on
    a fixed cadence and runs the consolidation sampler once per
    thaw. NOT instantiated in 10a -- the 10a wiring drove the
    freeze via ``AdamWFactory`` directly with ``frozen=set()``
    (no frozen params).

    Implementation contract (10b):
      - ``is_frozen(pid) -> bool`` returns True while the parameter
        identified by ``pid`` is in the current frozen set.
      - ``step()`` advances the controller's internal counter.
        Implementations choose WHEN to thaw (based on the
        ``thaw_steps`` cadence) and WHEN to call the consolidate
        sampler.

    10c stale-PID contract (additive):
      - ``refresh_frozen()`` is invoked by
        ``GrowthControllerImpl`` after every rollback (a
        ``StateStoreImpl.restore`` may re-allocate
        ``nn.Parameter`` Python objects; the controller's
        frozen set of ``id(p)`` values becomes stale). The
        implementation re-reads its frozen-set source
        (typically a closure over the live ``net`` returning
        fresh ``id(p)`` values) and replaces the set
        wholesale. Implementations without an external source
        may no-op (10b backwards-compat: the 10b controller
        was constructed with a literal ``frozen={...}`` that
        the caller owns). The contract is "after
        ``refresh_frozen()``, ``is_frozen(pid)`` reflects the
        CURRENT live ``id(p)`` values, not the pre-rollback
        ones".
    """

    @abstractmethod
    def is_frozen(self, pid: int) -> bool:
        raise NotImplementedError(
            "FreezeController.is_frozen(pid) is a contract"
        )

    @abstractmethod
    def step(self) -> None:
        raise NotImplementedError("FreezeController.step() is a contract")

    @abstractmethod
    def refresh_frozen(self) -> None:
        raise NotImplementedError(
            "FreezeController.refresh_frozen() is a contract "
            "(10c stale-PID fix)"
        )


class SaturationDetector(ABC):
    """Saturation-trigger contract (plan section A.1).

    Given the recent ``val_loss`` history, decides whether the
    controller should attempt a growth this round. The 10a
    implementation is a trivial step-budget trigger (always True
    after a fixed number of train steps); the real val-loss-plateau
    detector lands in Phase 10b.
    """

    @abstractmethod
    def should_grow(self, *, history: Sequence[float]) -> bool:
        raise NotImplementedError(
            "SaturationDetector.should_grow is a contract"
        )


class ConsolidationSampler(ABC):
    """Top-N consolidation sampler (plan section A.1).

    Periodic \"consolidate the best N runs into a single
    snapshot\" primitive. Phase 10c lands the real implementation;
    the 10a wiring does NOT instantiate this contract.
    """

    @abstractmethod
    def sample(self, *, candidates: Sequence[object]) -> Sequence[object]:
        raise NotImplementedError(
            "ConsolidationSampler.sample is a contract"
        )