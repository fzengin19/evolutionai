"""Keeping the activation matrices, not just the five numbers read off them.

Protocol section 6.3. `representation_probe` reduces a block's input and
output to a cosine, a relative residual norm and an effective rank. Those
three are the family's headline, and they are also a lossy summary of a
matrix that cannot be reconstructed once the probe returns: the candidate is
undocked, the optimizer state is gone and the corpus window has moved on.
Spectrum shape, per-token effect, sparsity, higher moments and every
representation feature nobody has proposed yet are derivable from the matrix
and from nothing else.

So the matrix is stored, on the pre-registered schedule of section 9.6 --
step 0, then powers of two, then the final step -- and the row carries the
hashes. The reading itself is unchanged and stays in the row where a human
can see it.

Two things this module refuses to do, both because the alternative is a
silent one:

* it does not skip a capture point that failed. A point that could not be
  taken is recorded as `not_measurable` WITH its reason, at that step index,
  so a gap in the series is visible as a gap rather than as a schedule that
  was never on;
* it does not vary by candidate. It is constructed from a horizon and takes
  a step index, and there is no argument that could make it capture more for
  a promising block than for a broken one. Telemetry that appears where the
  outcome is good is missingness correlated with the outcome, which no
  analysis can distinguish from a real effect.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

from .capture_schedule import capture_steps
from .row_contract import MeasurementStatus

#: What the store files these under. The step index is NOT part of the schema
#: id: two capture points that produced identical bytes are the same artifact
#: and should cost one entry, which is the whole point of addressing by
#: content. The step index lives on the row that references the entry.
INPUT_SCHEMA_ID = "representation/activation_input"
OUTPUT_SCHEMA_ID = "representation/activation_output"


class ActivationCapture:
    """Takes the scheduled pictures of one probe and remembers where they went.

    Args:
        horizon: how many steps this probe runs. Fixes the schedule at
            construction, so it cannot be re-derived per step from something
            that varies.
        sampler: given the docked handle and the fixed diagnostic batch,
            returns the block's `(input, output)` on that batch, or `None`
            when it cannot.
        diagnostic_batch: the batch drawn once per tour, identical for every
            candidate. Passed through rather than left to the sampler to
            remember, so a sampler reading the step's own training text is a
            visible wiring error rather than an invisible one.
        store: the section 6.2 side store. Optional so unit tests can run
            without a filesystem; with no store the points are recorded as
            unmeasurable, which is a smaller lie than recording nothing.
    """

    def __init__(
        self,
        *,
        horizon: int,
        sampler: Callable[[Any, Any], Any],
        diagnostic_batch: Any,
        store: Any = None,
    ) -> None:
        self._scheduled = frozenset(capture_steps(horizon))
        self._sampler = sampler
        self._diagnostic_batch = diagnostic_batch
        self._store = store
        self._points: list[dict[str, Any]] = []
        #: The most recent sample that was actually taken. The family's three
        #: headline scalars are read off THIS rather than off a fresh forward
        #: pass, so the cosine a row carries is recomputable from the bytes
        #: the same row points at -- an auditor can check the reading instead
        #: of trusting it. It also saves the probe one forward pass.
        self._last_sample: tuple[Any, Any] | None = None

    @property
    def points(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._points)

    @property
    def last_sample(self) -> tuple[Any, Any] | None:
        """The matrices of the most recent successful capture, or `None`.

        `None` means every scheduled point failed, and the caller must go and
        take its own reading rather than report nothing: a family that went
        quiet because its capture path broke is two losses, not one.
        """
        return self._last_sample

    def capture(self, step_index: int, handle: Any) -> None:
        """Take the picture for this step, if the schedule calls for one.

        Off-schedule steps return immediately and cost one set lookup, which
        is what lets this be called from the per-step callback.
        """
        step = int(step_index)
        if step not in self._scheduled:
            return
        self._points.append(self._take(step, handle))

    def _take(self, step: int, handle: Any) -> dict[str, Any]:
        if handle is None:
            return _unmeasurable(step, "no docked candidate to sample")
        if self._store is None:
            return _unmeasurable(
                step, "no side store was injected; the matrices cannot be kept"
            )
        try:
            sample = self._sampler(handle, self._diagnostic_batch)
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            return _unmeasurable(
                step, f"the activation sampler failed: {type(exc).__name__}: {exc}"
            )
        if not sample:
            return _unmeasurable(step, "the handle produced no activation sample")
        block_input, block_output = sample
        self._last_sample = (block_input, block_output)
        try:
            input_ref = self._store.put_matrix(
                block_input, schema_id=INPUT_SCHEMA_ID
            )
            output_ref = self._store.put_matrix(
                block_output, schema_id=OUTPUT_SCHEMA_ID
            )
        except (OSError, ValueError, TypeError) as exc:
            return _unmeasurable(
                step, f"the sample could not be stored: {type(exc).__name__}: {exc}"
            )
        return {
            "step_index": step,
            "status": MeasurementStatus.MEASURED.value,
            "reason": "",
            "input": input_ref.as_row_value(),
            "output": output_ref.as_row_value(),
        }


def _unmeasurable(step: int, reason: str) -> dict[str, Any]:
    """One point that could not be taken. The point still exists in the row.

    Dropping it would leave a shorter list that reads as a shorter schedule,
    and a shorter schedule is the thing section 9.6 forbids from varying.
    """
    return {
        "step_index": int(step),
        "status": MeasurementStatus.NOT_MEASURABLE.value,
        "reason": reason,
        "input": None,
        "output": None,
    }


def scheduled_steps(points: Sequence[dict[str, Any]]) -> tuple[int, ...]:
    """The step indices a captures list actually visited, in order."""
    return tuple(int(point["step_index"]) for point in points)


__all__ = [
    "ActivationCapture",
    "INPUT_SCHEMA_ID",
    "OUTPUT_SCHEMA_ID",
    "scheduled_steps",
]
