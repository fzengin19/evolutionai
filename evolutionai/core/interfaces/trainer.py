"""Train loop abstract base class (plan §3.7).

Phase 10 supersedes the old ``GrowthController`` stub that lived
in this module: the canonical contract is now in
``evolutionai/core/interfaces/growth.py``. This module keeps
``TrainLoop`` only. Do NOT re-introduce ``GrowthController`` here
(audit script would flag the duplicate).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from evolutionai.core.types import ProgressSnapshot, SegmentResult


class TrainLoop(ABC):
    """Per-step training loop contract (plan §3.7).

    OWNERSHIP RULE: TrainLoop is the SOLE owner of the per-step training
    cycle. Probe and IntegrationStrategy DO NOT rewrite the step loop - they
    DRIVE an existing TrainLoop (configuring steps, LR, mask, and corpus). If
    this rule is violated, the project re-creates the god-loop we are
    explicitly leaving behind.
    """

    @abstractmethod
    def run_segment(
        self,
        *,
        steps: int,
        on_progress: Callable[[ProgressSnapshot], None] | None = None,
        on_val: Callable[[float], None] | None = None,
        stop_flag: Callable[[], bool] | None = None,
    ) -> SegmentResult:
        raise NotImplementedError("TrainLoop.run_segment is a contract stub")

    def set_island_start_idx(self, idx: int) -> None:
        """Phase 10 §2.5: move the frozen-base / trainable-island split.

        The growth controller calls this AFTER each commit + freeze so the
        next ``run_segment`` runs ``forward_split_for_backward`` with the
        new island (``idx`` = index of the first trainable block; ``-1`` =
        full-autograd plain forward). Concrete loops drive the efficient
        frozen-base backward; the default is a no-op so scripted test
        loops (which do not run a real forward) are unaffected.
        """
        return None

    def rng_state(self) -> dict:
        """Return the loop's internal sampler RNG state (plan F0-3).

        The periodic-checkpoint driver persists this so a resumed run
        draws the exact same batch sequence (byte-exact continuation).
        The default returns an empty dict for scripted test loops that
        own no sampler.
        """
        return {}

    def set_rng_state(self, state: dict) -> None:
        """Restore the sampler RNG state captured by :meth:`rng_state`."""
        return None

    def set_step_offset(self, offset: int) -> None:
        """Set the global-step offset for schedule queries (plan F0-3).

        ``run_segment`` numbers steps from 1 within each segment; when an
        outer driver splits one logical run into wall-clock slices, the LR
        schedule must still see the GLOBAL step. Default is a no-op for
        loops without a schedule.
        """
        return None
