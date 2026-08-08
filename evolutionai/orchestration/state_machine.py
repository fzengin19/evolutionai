"""EngineSM: top-level engine state machine (Phase 11a vertical slice).

A 3-state machine driving the long-horizon growth run:

  WARM  : K pre-training steps via ``TrainLoop.run_segment``.
          The base network is trained on the warm corpus with
          NO growths; this is the "calibrate the base before
          we try to grow" pre-phase.
  GROW  : ``GrowthController.run(stop_flag)`` for N rounds.
          Each round the controller trains, detects saturation,
          and (optionally) grows + integrates + monitors for
          regression rollbacks.
  DONE  : terminal. ``final_report`` carries the
          ``GrowthReport`` + the warm-step count.

Layering contract: ``EngineSM`` is the SOLE owner of the
warm/grow/done transition. It calls into the injected
``TrainLoop`` + ``GrowthController`` -- it does NOT duplicate
any per-step training logic (plan §3.7 ownership rule). The
state machine's only job is the LIFECYCLE orchestration
("which phase are we in right now + how do we transition").

Resume contract: ``EngineSM.resume(checkpoint)`` restores the
state machine's ``_state`` + counters + warm/grow progress
from a ``RunStateCheckpoint``. After ``resume``, ``run()``
continues from where the paused run would have been (the
checkpoint's ``warm_steps_done`` decides whether the warm
phase is fully done; the ``round`` field decides how many
growth rounds have already completed).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from evolutionai.core.interfaces.growth import GrowthController
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.records import SegmentResult
from evolutionai.orchestration.run_state import RunStateCheckpoint


# State names as constants (string-typed ``step()`` return is
# fine for a vertical slice; a future ``Enum`` swap is
# forward-compatible because no caller does string-equality
# checks on the names yet).
STATE_WARM = "WARM"
STATE_GROW = "GROW"
STATE_DONE = "DONE"


class EngineSM:
    """WARM -> GROW -> DONE state machine.

    Args:
        train_loop: the ``TrainLoop`` that drives the WARM
            phase. ``run_segment`` is called once per warm
            step until ``warm_steps`` total steps are
            consumed.
        growth_controller: the ``GrowthController`` that
            drives the GROW phase. ``run(stop_flag)`` is
            called until ``max_growth_rounds`` rounds have
            completed or ``stop_flag()`` returns True.
        warm_steps: K -- number of pre-training steps in
            the WARM phase.
        max_growth_rounds: N -- cap on the GROW phase's
            ``max_rounds`` config.
    """

    def __init__(
        self,
        *,
        train_loop: TrainLoop,
        growth_controller: GrowthController,
        warm_steps: int = 0,
        max_growth_rounds: int = 2,
    ) -> None:
        if warm_steps < 0:
            raise ValueError(
                f"EngineSM warm_steps must be >= 0; got {warm_steps}"
            )
        if max_growth_rounds < 0:
            raise ValueError(
                f"EngineSM max_growth_rounds must be >= 0; "
                f"got {max_growth_rounds}"
            )
        self._train_loop = train_loop
        self._growth_controller = growth_controller
        self._warm_steps_target = int(warm_steps)
        self._max_growth_rounds = int(max_growth_rounds)
        # Mutable runtime state.
        self._state: str = STATE_WARM
        self._warm_steps_done: int = 0
        self._growth_report: dict[str, Any] = {}

    @property
    def state(self) -> str:
        return self._state

    @property
    def warm_steps_done(self) -> int:
        return self._warm_steps_done

    def resume(self, checkpoint: RunStateCheckpoint) -> None:
        """Restore runtime state from ``checkpoint``.

        The caller (``build_graph`` + the resume test)
        restores the live ``net`` + ``optim`` byte-exactly
        via ``StateStoreImpl.restore`` BEFORE calling
        ``resume``. ``resume`` only sets the state-machine
        metadata (which phase, how many warm steps, the
        growth report, etc.).

        The growth controller's own ``GrowthRunConfig.max_rounds``
        is NOT adjusted here -- and the caller must NOT reduce it
        either. The production restore path
        (``scripts/grow.py:_restore_run_state_checkpoint``) keeps the
        ORIGINAL ``max_rounds`` and re-injects the controller's
        ``_round`` counter from the checkpoint: the run loop
        ``while self._round < max_rounds`` then drives exactly the
        remaining rounds AND the per-round CRN seed
        (``seed + _round``) continues byte-exactly. Reducing
        ``max_rounds`` instead would double-subtract the completed
        rounds and shift every remaining round's seed.
        """
        self._state = checkpoint.growth_report.get(
            "state_after_warm", STATE_GROW,
        ) if checkpoint.warm_steps_done >= self._warm_steps_target else STATE_WARM
        self._warm_steps_done = int(checkpoint.warm_steps_done)
        self._growth_report = dict(checkpoint.growth_report)

    def run(
        self,
        *,
        stop_flag: Callable[[], bool] | None = None,
    ) -> dict:
        """Drive the state machine to completion.

        Returns a plain ``dict`` with keys ``"state"``,
        ``"warm_steps"``, ``"growth_report"`` -- the
        composition-root wiring wraps this into a
        ``core.types.records.EngineReport`` value object. The
        orchestration module itself MUST NOT instantiate the
        value object (plan §3.8 / §3.9-A: concrete
        instantiation lives only in
        ``evolutionai.orchestration.wiring`` or value-object
        layers).

        ``stop_flag`` is consulted between warm steps and
        between growth rounds (NOT inside a step / round --
        the inner training + integration is atomic for a
        given round). When ``stop_flag`` returns True the
        machine transitions to ``DONE`` early (a resume
        can pick up from the checkpoint captured
        immediately after).
        """
        stop = stop_flag if stop_flag is not None else (lambda: False)
        # ---- WARM ----
        while (
            self._state == STATE_WARM
            and self._warm_steps_done < self._warm_steps_target
            and not stop()
        ):
            # `[HOTFIX 2026-08-03]` The warm step is also a strict
            # ``steps_used == requested_steps`` contract: a zero-progress
            # warm (``steps_used=0`` after OOM) must NOT silently advance
            # the step counter -- the GROW phase would then run against a
            # warm-cool-shaped optimiser state and on stale history. Wrap
            # both the thrown-exception and the partial-segment paths as
            # ``InsufficientTrainingStepsError`` so the run aborts on a
            # typed domain exception, not a bare ``RuntimeError``.
            try:
                seg: SegmentResult = self._train_loop.run_segment(steps=1)
            except RuntimeError as exc:
                from evolutionai.core.errors import (
                    InsufficientTrainingStepsError,
                )
                raise InsufficientTrainingStepsError(
                    "EngineSM: requested 1 warm step from "
                    f"TrainLoop.run_segment but the call raised ({exc!r}); "
                    "zero real warm steps completed and the run is invalid.",
                    requested_steps=1,
                    actual_steps=0,
                ) from exc
            if int(seg.steps_used) != 1:
                from evolutionai.core.errors import (
                    InsufficientTrainingStepsError,
                )
                raise InsufficientTrainingStepsError(
                    f"EngineSM: requested 1 warm step but got "
                    f"steps_used={seg.steps_used}; the warm phase cannot "
                    "continue on a partial step.",
                    requested_steps=1,
                    actual_steps=int(seg.steps_used),
                )
            # The warm phase is a no-op for the test surface
            # (the controller's recipe / detector are not
            # invoked here); we just advance the step count.
            # The ``closing_loss`` is intentionally ignored --
            # the warm phase is mechanical, not a quality
            # gate (campaign-only).
            del seg
            self._warm_steps_done += 1
        if (
            self._state == STATE_WARM
            and self._warm_steps_done >= self._warm_steps_target
        ):
            self._state = STATE_GROW

        # ---- GROW ----
        if self._state == STATE_GROW:
            report = self._growth_controller.run(
                stop_flag=lambda: stop() or self._state == STATE_DONE,
            )
            self._growth_report = {
                "rounds": int(report.rounds),
                "final_block_count": int(report.final_block_count),
                "commits": int(report.commits),
                "rollbacks": int(report.rollbacks),
                "final_loss": float(report.final_loss),
            }
            self._state = STATE_DONE
        return {
            "state": self._state,
            "warm_steps": int(self._warm_steps_done),
            "growth_report": dict(self._growth_report),
        }
