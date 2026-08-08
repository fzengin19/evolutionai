"""Checkpoint driver that lands on the historical base's autosave steps."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from evolutionai.core.types.progress import ProgressSnapshot
from evolutionai.core.types.records import SegmentResult
from evolutionai.training.periodic_checkpoint import PeriodicCheckpointDriver

REFERENCE_CHECKPOINT_STEPS = (
    2_931,
    5_862,
    8_802,
    11_884,
    14_920,
    17_813,
)

_ACTIVE_MODULE = None
_ACTIVE_TELEMETRY = None


def bind_runtime(module, telemetry) -> None:
    global _ACTIVE_MODULE, _ACTIVE_TELEMETRY
    _ACTIVE_MODULE = module
    _ACTIVE_TELEMETRY = telemetry


class ReferenceStepCheckpointDriver(PeriodicCheckpointDriver):
    """Drive TrainLoop in segments ending exactly at reference checkpoints."""

    def _save(self, global_step: int) -> Path:
        path = self._ckpt_dir / f"ckpt_step_{int(global_step):010d}.pt"
        self._store.save(
            path=path,
            net=self._net,
            optim=self._optimizer,
            scaler=None,
            step=int(global_step),
            extra=self.runtime_extra(global_step),
        )
        self._rotate()
        if _ACTIVE_TELEMETRY is not None:
            _ACTIVE_TELEMETRY.emit(
                {
                    "event": "checkpoint",
                    "path": str(path),
                    "step": int(global_step),
                    "kind": "historical_step_match",
                }
            )
        return path

    def run(
        self,
        *,
        total_steps: int,
        start_step: int = 0,
        on_progress: Callable[[ProgressSnapshot], None] | None = None,
        on_val: Callable[[float], None] | None = None,
        stop_flag: Callable[[], bool] | None = None,
    ) -> SegmentResult:
        end_step = int(start_step) + int(total_steps)
        boundaries = [
            step for step in REFERENCE_CHECKPOINT_STEPS if int(start_step) < step <= end_step
        ]
        if not boundaries or boundaries[-1] != end_step:
            boundaries.append(end_step)

        current = int(start_step)
        curves: list[float] = []
        closing = 0.0
        extras: dict[str, Any] = {}
        for boundary in boundaries:
            if boundary <= current:
                continue

            def shifted(snapshot: ProgressSnapshot, offset: int = current) -> None:
                global_step = offset + int(snapshot.step)
                if _ACTIVE_MODULE is not None:
                    _ACTIVE_MODULE.set_training_step(global_step)
                if on_progress is not None:
                    on_progress(
                        ProgressSnapshot(
                            step=global_step,
                            loss=snapshot.loss,
                            val_loss=snapshot.val_loss,
                            lr=snapshot.lr,
                            extras=snapshot.extras,
                        )
                    )

            self._loop.set_step_offset(current)
            requested = boundary - current
            segment = self._loop.run_segment(
                steps=requested,
                on_progress=shifted,
                on_val=on_val,
                stop_flag=stop_flag,
            )
            used = int(segment.steps_used)
            current += used
            curves.extend(segment.loss_curve)
            closing = float(segment.closing_loss)
            extras = dict(segment.extras)
            if used < requested:
                break
            if current in REFERENCE_CHECKPOINT_STEPS:
                self._save(current)
            if stop_flag is not None and stop_flag():
                break

        return SegmentResult(
            closing_loss=closing,
            steps_used=current - int(start_step),
            loss_curve=tuple(curves),
            extras=extras,
        )
