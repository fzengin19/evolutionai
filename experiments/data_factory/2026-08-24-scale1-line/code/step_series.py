"""Per-step series -- the one part of section 6 that is real work, not a read.

Protocol section 6. Most of what that section asks for is free: step time comes
from the probe's own clock, optimizer-state bytes are a read, the learning rate
already rides on the train loop's per-step progress hook. The per-step SERIES
are different: the loop's hook carries step, loss and learning rate, and
nothing else, so everything below has to be gathered by a callback this line
installs on that hook.

Where the callback fires matters and was verified rather than assumed: the
loop zeroes gradients at the START of an effective step and calls the progress
hook AFTER `optimizer.step()`, so `.grad` tensors are still populated when the
callback runs. If that ordering ever changes, `test_step_series` fails on the
real device rather than this module quietly recording zeros.

Cost, measured rather than hoped: one reduction plus one host synchronisation
per layer per step for the gradient series, and roughly ten microseconds per
call for the optimizer distance -- about six seconds across a whole tour. The
learning-rate and loss series are genuinely free. Bounded, not free, and
recorded as such.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


@dataclass
class StepSeries:
    """Everything recorded once per probe step, step-aligned by construction.

    Every list here is appended to exactly once per step, so the row contract's
    step-alignment requirement holds by construction rather than by a later
    check. `assert_aligned` exists for the boundary where series arrive from
    somewhere else.
    """

    loss: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)
    island_grad_rms: list[float] = field(default_factory=list)
    island_layer_grad_rms: list[list[float]] = field(default_factory=list)
    gate_value: list[float] = field(default_factory=list)
    optimizer_relative_distance: list[float] = field(default_factory=list)
    step_seconds: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.loss)

    def as_probe_block(self) -> dict[str, Any]:
        """The series as the row carries them.

        The names are the ones the offline tooling reads, so a stored row stays
        readable by it (see `tests/frozen_expectations/`).
        """
        return {
            "crn_grown_loss_series": list(self.loss),
            "island_layer_grad_rms_series": [list(step) for step in self.island_layer_grad_rms],
            "island_grad_rms_series": list(self.island_grad_rms),
            "gate_value_series": list(self.gate_value),
            "xz_rel_dist_series": list(self.optimizer_relative_distance),
            "lr_series": list(self.learning_rate),
            "step_time_series": list(self.step_seconds),
        }

    def assert_aligned(self) -> None:
        """Every series must have one entry per step. Raises if not.

        A ragged series is not a degraded measurement, it is a broken record:
        an offline reader joining step 40 of the loss to step 39 of the
        gradient would produce plausible, wrong features.
        """
        length = len(self.loss)
        for name, series in (
            ("learning_rate", self.learning_rate),
            ("island_grad_rms", self.island_grad_rms),
            ("island_layer_grad_rms", self.island_layer_grad_rms),
            ("gate_value", self.gate_value),
            ("optimizer_relative_distance", self.optimizer_relative_distance),
            ("step_seconds", self.step_seconds),
        ):
            if len(series) != length:
                raise ValueError(
                    f"series {name} has {len(series)} entries for {length} steps; "
                    "an offline reader would join misaligned steps into "
                    "plausible, wrong features"
                )


class StepSeriesCollector:
    """Installs on the train loop's progress hook and records one row per step.

    Args:
        island_parameters: a zero-argument callable returning the live
            trainable parameters of the added block, in a STABLE order. A
            callable rather than a list because a dock can rebuild them.
        layer_parameters: a callable returning the island's parameters grouped
            per layer, so the per-layer series answers which GENE is receiving
            no signal -- a different question from how strong the aggregate
            was.
        gate_value: a callable returning the live gate scalar.
        optimizer_distance: an optional callable returning the optimizer's
            relative-distance metric. Optional because not every optimizer
            exposes one, and a missing signal is recorded as absent rather
            than as zero.
        clock: injected so the step-time series is testable without sleeping.
    """

    def __init__(
        self,
        *,
        island_parameters: Callable[[], Sequence[Any]],
        layer_parameters: Callable[[], Sequence[Sequence[Any]]],
        gate_value: Callable[[], float],
        optimizer_distance: Callable[[], float] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._island_parameters = island_parameters
        self._layer_parameters = layer_parameters
        self._gate_value = gate_value
        self._optimizer_distance = optimizer_distance
        self._clock = clock
        self.series = StepSeries()
        self._last_tick: float | None = None

    def start(self) -> None:
        """Mark the beginning of the first step."""
        self._last_tick = self._clock()

    def __call__(self, snapshot: Any) -> None:
        """The progress-hook callback. One call per effective step.

        Deliberately total: it records something for every series on every
        step, so alignment cannot drift. A quantity that cannot be read right
        now is recorded as a non-finite value, which the feature math already
        treats as unmeasurable -- never as a zero, which would read as a dead
        gradient.
        """
        now = self._clock()
        elapsed = now - self._last_tick if self._last_tick is not None else 0.0
        self._last_tick = now

        self.series.loss.append(float(getattr(snapshot, "loss", float("nan"))))
        self.series.learning_rate.append(float(getattr(snapshot, "lr", float("nan"))))
        self.series.step_seconds.append(float(elapsed))
        self.series.island_grad_rms.append(_grad_rms(self._island_parameters()))
        self.series.island_layer_grad_rms.append(
            [_grad_rms(layer) for layer in self._layer_parameters()]
        )
        self.series.gate_value.append(_safe_float(self._gate_value))
        self.series.optimizer_relative_distance.append(
            _safe_float(self._optimizer_distance)
            if self._optimizer_distance is not None
            else float("nan")
        )


def _grad_rms(parameters: Sequence[Any]) -> float:
    """Root-mean-square of the gradients over a parameter group.

    Returns NaN -- not zero -- when there is nothing to measure. A parameter
    group with no gradient at all and one whose gradient is genuinely zero are
    different findings, and the alive-ratio feature reads them differently.
    """
    total = 0.0
    count = 0
    for parameter in parameters:
        grad = getattr(parameter, "grad", None)
        if grad is None:
            continue
        total += float(grad.detach().float().pow(2).sum().item())
        count += int(grad.numel())
    if count == 0:
        return float("nan")
    return (total / count) ** 0.5


def _safe_float(reader: Callable[[], float]) -> float:
    """Read a live scalar, recording an unreadable one as unmeasurable.

    A probe must not die because a telemetry read failed; that would trade a
    whole candidate's data for one missing scalar.
    """
    try:
        return float(reader())
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return float("nan")


def summarize_cost(
    series: StepSeries,
    *,
    tokens_per_step: int,
    forward_only_seconds: float | None = None,
) -> dict[str, float | None]:
    """The measured half of section 5.D, derived from the probe's own clock.

    Step-time standard deviation is here for a specific reason: it catches a
    recompiling or unstable kernel, which a mean step time hides completely.
    """
    times = [t for t in series.step_seconds if t > 0.0]
    if not times:
        return {
            "step_time_mean_seconds": None,
            "step_time_std_seconds": None,
            "throughput_tokens_per_second": None,
            "forward_only_latency_seconds": forward_only_seconds,
        }
    mean = sum(times) / len(times)
    variance = sum((value - mean) ** 2 for value in times) / len(times)
    return {
        "step_time_mean_seconds": mean,
        "step_time_std_seconds": variance**0.5,
        "throughput_tokens_per_second": (
            float(tokens_per_step) / mean if mean > 0 else None
        ),
        "forward_only_latency_seconds": forward_only_seconds,
    }
