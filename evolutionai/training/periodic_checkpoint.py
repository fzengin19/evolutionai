"""Wall-clock periodic checkpointing driver (base plan F0-3).

Drives an existing :class:`TrainLoop` in SLICES sized from the measured
sec/step so an atomic checkpoint lands roughly every ``save_interval_s``
of wall-clock time (spec constant 1800 s; not a CLI flag anywhere). The
step loop itself is never rewritten -- the driver only decides how many
steps each ``run_segment`` call covers (plan section 3.7 ownership rule:
drivers DRIVE the loop, they do not own the step cycle).

The checkpoint payload extends the store's model+optimizer+step core with
the runtime state a byte-exact resume needs: torch CPU/CUDA RNG, the
loop's sampler RNG (:meth:`TrainLoop.rng_state`), and whatever the
composition root supplies via ``extra_fn`` (val history, batch plan,
consumed tokens, resolved run spec). Rotation keeps the last
``keep_last`` periodic files, or ALL of them when ``keep_last`` is 0
(the whole training history stays on disk); the atomic
tmp->fsync->rename write is the store's contract.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from evolutionai.core.types.progress import ProgressSnapshot
from evolutionai.core.types.progress import ProgressSnapshot as _ProgressSnapshot
from evolutionai.core.types.records import SegmentResult
from evolutionai.core.types.records import SegmentResult as _SegmentResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from evolutionai.core.interfaces.checkpoint import CheckpointStore
    from evolutionai.core.interfaces.trainer import TrainLoop

__all__ = ["PeriodicCheckpointDriver", "SAVE_INTERVAL_S", "KEEP_LAST"]

# Base-run spec constants (docs/plans/2026-07-02-base-plan.md).
SAVE_INTERVAL_S = 1800.0
KEEP_LAST = 0  # 0 == keep every periodic checkpoint (mirrors BaseRunSpec.ckpt_keep)

# Conservative first slice: small enough that the first sec/step
# measurement exists within a minute or two even on a slow config.
_FIRST_SLICE_STEPS = 20

_CKPT_PATTERN = "ckpt_step_*.pt"


def _ckpt_name(step: int) -> str:
    return f"ckpt_step_{int(step):010d}.pt"


class PeriodicCheckpointDriver:
    """Slice ``run_segment`` by wall-clock and checkpoint atomically between slices."""

    def __init__(
        self,
        *,
        loop: TrainLoop,
        store: CheckpointStore,
        net: Any,
        optimizer: Any,
        ckpt_dir: Path,
        save_interval_s: float = SAVE_INTERVAL_S,
        keep_last: int = KEEP_LAST,
        first_slice_steps: int = _FIRST_SLICE_STEPS,
        extra_fn: Callable[[int], dict] | None = None,
        on_saved: Callable[[Path, int], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if save_interval_s < 0:
            raise ValueError(f"save_interval_s must be >= 0, got {save_interval_s}")
        if keep_last < 0:
            raise ValueError(f"keep_last must be >= 0, got {keep_last}")
        if first_slice_steps < 1:
            raise ValueError(f"first_slice_steps must be >= 1, got {first_slice_steps}")
        self._loop = loop
        self._store = store
        self._net = net
        self._optimizer = optimizer
        self._ckpt_dir = Path(ckpt_dir)
        self._save_interval_s = float(save_interval_s)
        self._keep_last = int(keep_last)
        self._first_slice_steps = int(first_slice_steps)
        self._extra_fn = extra_fn
        self._on_saved = on_saved
        self._clock = clock

    # -- resume ---------------------------------------------------------

    @staticmethod
    def apply_rng(extra: dict, loop: TrainLoop) -> None:
        """Restore the RNG payload written by :meth:`runtime_extra`.

        Safe on a payload without the ``rng`` key (old checkpoints):
        nothing is touched, the resume simply is not batch-exact.
        """
        rng = extra.get("rng") if isinstance(extra, dict) else None
        if not isinstance(rng, dict):
            return
        cpu_state = rng.get("torch_cpu")
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.to(torch.uint8).cpu())
        cuda_states = rng.get("torch_cuda")
        if torch.cuda.is_available() and isinstance(cuda_states, (list, tuple)):
            torch.cuda.set_rng_state_all(
                [s.to(torch.uint8).cpu() for s in cuda_states]
            )
        loop_state = rng.get("loop_numpy")
        if isinstance(loop_state, dict) and loop_state:
            loop.set_rng_state(loop_state)

    # -- save -----------------------------------------------------------

    def runtime_extra(self, global_step: int) -> dict:
        extra: dict[str, Any] = {}
        if self._extra_fn is not None:
            extra.update(self._extra_fn(int(global_step)))
        extra["rng"] = {
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "loop_numpy": self._loop.rng_state(),
        }
        return extra

    def _save(self, global_step: int) -> Path:
        path = self._ckpt_dir / _ckpt_name(global_step)
        self._store.save(
            path=path,
            net=self._net,
            optim=self._optimizer,
            scaler=None,
            step=int(global_step),
            extra=self.runtime_extra(global_step),
        )
        self._rotate()
        if self._on_saved is not None:
            self._on_saved(path, int(global_step))
        return path

    def _rotate(self) -> None:
        # keep_last <= 0 means keep EVERY periodic checkpoint (no deletion),
        # so the full training history stays on disk for later analysis.
        if self._keep_last <= 0:
            return
        files = sorted(self._ckpt_dir.glob(_CKPT_PATTERN))
        for stale in files[: -self._keep_last]:
            stale.unlink(missing_ok=True)

    # -- drive ----------------------------------------------------------

    def run(
        self,
        *,
        total_steps: int | None,
        start_step: int = 0,
        on_progress: Callable[[ProgressSnapshot], None] | None = None,
        on_val: Callable[[float], None] | None = None,
        stop_flag: Callable[[], bool] | None = None,
    ) -> SegmentResult:
        """Run a bounded or saturation-driven segment in wall-clock slices.

        ``start_step`` is the resumed global position: progress snapshots
        and the LR schedule both see global step numbers, and checkpoint
        files are named by global step.
        """
        total = None if total_steps is None else int(total_steps)
        if total is not None and total < 0:
            raise ValueError(f"total_steps must be >= 0 or None, got {total_steps}")
        done = 0
        curves: list[float] = []
        last_extras: dict[str, Any] = {}
        terminated_early = False
        closing = 0.0
        last_save = self._clock()
        sec_per_step: float | None = None
        while total is None or done < total:
            remaining = None if total is None else total - done
            if sec_per_step is None:
                slice_steps = (
                    self._first_slice_steps
                    if remaining is None
                    else min(self._first_slice_steps, remaining)
                )
            else:
                budget = self._save_interval_s - (self._clock() - last_save)
                slice_steps = max(1, int(math.ceil(max(budget, 0.0) / sec_per_step)))
                if remaining is not None:
                    slice_steps = min(slice_steps, remaining)
            global_done = start_step + done

            def _shifted(
                snap: ProgressSnapshot, _offset: int = global_done
            ) -> None:
                if on_progress is not None:
                    on_progress(
                        _ProgressSnapshot(
                            step=_offset + snap.step,
                            loss=snap.loss,
                            val_loss=snap.val_loss,
                            lr=snap.lr,
                            extras=snap.extras,
                        )
                    )

            self._loop.set_step_offset(global_done)
            t0 = self._clock()
            seg = self._loop.run_segment(
                steps=slice_steps,
                on_progress=_shifted if on_progress is not None else None,
                on_val=on_val,
                stop_flag=stop_flag,
            )
            t1 = self._clock()
            done += int(seg.steps_used)
            curves.extend(seg.loss_curve)
            closing = seg.closing_loss
            last_extras = dict(seg.extras)
            if seg.steps_used > 0:
                sec_per_step = max((t1 - t0) / float(seg.steps_used), 1e-9)
            if seg.steps_used < slice_steps:
                # The loop terminated early (non-finite loss / stop flag);
                # do not spin on zero-progress slices.
                terminated_early = True
                break
            if (total is None or done < total) and (
                self._clock() - last_save
            ) >= self._save_interval_s:
                self._save(start_step + done)
                last_save = self._clock()
            if stop_flag is not None and stop_flag():
                break
        if terminated_early:
            last_extras["terminated_early"] = True
        return _SegmentResult(
            closing_loss=closing,
            steps_used=done,
            loss_curve=tuple(curves),
            extras=last_extras,
        )
