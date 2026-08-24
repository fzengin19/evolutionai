"""Dock a candidate, measure it, put the base back exactly as it was.

Protocol sections 4.1, 6 and 8.7. One probe is: capture the base state, append
the candidate through the library's own mask wrapper, build an island-only
optimizer over the new block, train for the horizon's step count on
common-random-number batches from the fixed probe region while a callback
records the per-step series, then restore the base byte-exactly.

**Why the base arm is forward-only, and how that was settled rather than
guessed.** The drop is `median(base - grown)` on IDENTICAL batches. Whether
the base arm should also TRAIN for those steps looks like a judgement call, but
the protocol already fixes it: the null canary docks a block with no trainable
parameters at all, so its grown arm performs no update, and section 4.9c
requires its grown series to equal the base series ELEMENT BY ELEMENT. That is
only possible if the base arm is forward-only. So it is: the base arm is the
frozen base's loss on the same batches, no optimizer, no update.

Two consequences worth stating:

* the base arm is a property of `(base state, rung, crn seed)` and NOT of the
  candidate, so it is measured ONCE per rung and shared by every candidate at
  that rung. Recomputing it per candidate would multiply the event's cost by
  the cohort size for an identical answer.
* a level shift common to both arms cancels exactly, which is what section 8.7
  rests on. What does not cancel is an interaction, and that is why the probe
  region is fixed and the consumed fraction is recorded.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .features import derive
from .health import assess, assess_recovery
from .step_series import StepSeries, StepSeriesCollector, summarize_cost


class ProbeStatus:
    """What happened to a probe. Read by the analysis tooling and by the
    extreme-horizon cohort selector, so the values are part of the contract."""

    COMPLETED = "completed"
    CONSTRUCT_FAILED = "construct_failed"
    FAILED = "failed"


@dataclass
class ProbeResult:
    """One candidate at one horizon, before it becomes a row."""

    candidate_id: str
    horizon: int
    steps_requested: int
    probe_status: str
    base_loss_series: list[float] = field(default_factory=list)
    series: StepSeries = field(default_factory=StepSeries)
    dock_time_loss: float | None = None
    identity_preserved: bool = True
    constructed: bool = True
    cost: dict[str, Any] = field(default_factory=dict)
    detail: str = ""

    def as_probe_block(self) -> dict[str, Any]:
        block = self.series.as_probe_block()
        block.update(
            {
                "probe_status": self.probe_status,
                "steps_requested": int(self.steps_requested),
                "crn_base_loss_series": list(self.base_loss_series),
                "dock_time_loss": self.dock_time_loss,
                "attached_loss_source": "island_only_optimizer",
            }
        )
        return block

    def features(self) -> dict[str, Any]:
        """Derived scalars. Empty when the probe produced no series."""
        if not self.series.loss or self.dock_time_loss is None:
            return {}
        return derive(
            base_loss_series=self.base_loss_series,
            grown_loss_series=self.series.loss,
            dock_time_loss=self.dock_time_loss,
            island_grad_rms_series=self.series.island_grad_rms,
            island_layer_grad_rms_series=self.series.island_layer_grad_rms,
            gate_value_series=self.series.gate_value,
            optimizer_relative_distance_series=(
                self.series.optimizer_relative_distance
            ),
        )

    def health(self, *, spike_bound: float):
        """The health verdict for this probe."""
        return assess(
            constructed=self.constructed,
            identity_preserved=self.identity_preserved,
            loss_series=self.series.loss,
            dock_time_loss=self.dock_time_loss if self.dock_time_loss is not None else 0.0,
            island_alive_ratio=_alive_ratio(self.series.island_grad_rms),
            max_loss_spike=_max_spike(self.series.loss, self.dock_time_loss),
            spike_bound=spike_bound,
        )

    def recovery(self, *, spike_bound: float):
        return assess_recovery(
            verdict=self.health(spike_bound=spike_bound),
            final_loss=self.series.loss[-1] if self.series.loss else float("inf"),
            dock_time_loss=self.dock_time_loss if self.dock_time_loss is not None else 0.0,
            max_loss_spike=_max_spike(self.series.loss, self.dock_time_loss),
            spike_bound=spike_bound,
            island_alive_ratio=_alive_ratio(self.series.island_grad_rms),
        )


def _alive_ratio(series: Sequence[float]) -> float:
    from .features import alive_ratio

    value = alive_ratio(series)
    return 0.0 if value is None else value


def _max_spike(series: Sequence[float], dock_time_loss: float | None) -> float:
    from .features import max_loss_spike

    if dock_time_loss is None:
        return 0.0
    value = max_loss_spike(series, dock_time_loss=dock_time_loss)
    return 0.0 if value is None else value


class BaseArm:
    """The forward-only reference series, measured once per rung and shared.

    Keyed by `(base fingerprint, horizon, crn seed)`. All three must match for
    a cached series to be reused: a different base is a different model, a
    different horizon is a different number of batches, and a different seed is
    different text.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[str, int, int], tuple[float, ...]] = {}

    def get_or_measure(
        self,
        *,
        base_fingerprint: str,
        horizon: int,
        crn_seed: int,
        measure: Callable[[], Sequence[float]],
    ) -> tuple[float, ...]:
        key = (str(base_fingerprint), int(horizon), int(crn_seed))
        if key not in self._entries:
            self._entries[key] = tuple(float(value) for value in measure())
        return self._entries[key]

    def __len__(self) -> int:
        return len(self._entries)


class ProbeRunner:
    """Runs one probe and restores the base afterwards.

    Every collaborator is INJECTED, for the usual reason and one specific one:
    the dock must go through the same wrapper factory the growth controller
    uses, or the probe would be measuring a different construction than the one
    that eventually commits.

    Args:
        dock: appends a candidate to the live net and returns a handle exposing
            `island_parameters()`, `layer_parameters()`, `gate_value()` and
            `undock()`.
        capture: snapshots the live state before docking.
        restore: puts the snapshot back afterwards. Called in a `finally`, so a
            probe that raises still leaves the base as it was -- a probe that
            damaged the chain it was measuring would corrupt every later event.
        run_steps: trains the island for N steps, feeding a progress callback.
        base_forward: the forward-only base loss on the same batches.
        base_fingerprint: identifies the current base state for the arm cache.
    """

    def __init__(
        self,
        *,
        dock: Callable[[Any], Any],
        capture: Callable[[], Any],
        restore: Callable[[Any], None],
        run_steps: Callable[..., None],
        base_forward: Callable[..., Sequence[float]],
        base_fingerprint: Callable[[], str],
        base_arm: BaseArm | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._dock = dock
        self._capture = capture
        self._restore = restore
        self._run_steps = run_steps
        self._base_forward = base_forward
        self._base_fingerprint = base_fingerprint
        self._base_arm = base_arm if base_arm is not None else BaseArm()
        self._clock = clock

    @property
    def base_arm(self) -> BaseArm:
        return self._base_arm

    def probe(
        self,
        *,
        candidate_id: str,
        spec: Any,
        horizon: int,
        crn_seed: int,
        tokens_per_step: int,
    ) -> ProbeResult:
        """Measure one candidate at one horizon."""
        steps = int(horizon)
        base_series = list(
            self._base_arm.get_or_measure(
                base_fingerprint=self._base_fingerprint(),
                horizon=steps,
                crn_seed=int(crn_seed),
                measure=lambda: self._base_forward(steps=steps, crn_seed=int(crn_seed)),
            )
        )

        snapshot = self._capture()
        handle = None
        result = ProbeResult(
            candidate_id=str(candidate_id),
            horizon=steps,
            steps_requested=steps,
            probe_status=ProbeStatus.FAILED,
            base_loss_series=base_series,
        )
        try:
            try:
                handle = self._dock(spec)
            except Exception as exc:  # noqa: BLE001 -- a build failure is DATA
                # A candidate that cannot be constructed is a recorded outcome,
                # not an error to propagate: the generator produced it, and how
                # often it produces unbuildable blocks is itself a finding.
                result.constructed = False
                result.probe_status = ProbeStatus.CONSTRUCT_FAILED
                result.detail = f"{type(exc).__name__}: {exc}"
                return result

            result.identity_preserved = bool(handle.identity_preserved())
            result.dock_time_loss = float(base_series[0]) if base_series else None

            collector = StepSeriesCollector(
                island_parameters=handle.island_parameters,
                layer_parameters=handle.layer_parameters,
                gate_value=handle.gate_value,
                optimizer_distance=getattr(handle, "optimizer_distance", None),
                clock=self._clock,
            )
            collector.start()
            self._run_steps(
                steps=steps, crn_seed=int(crn_seed), on_progress=collector
            )
            collector.series.assert_aligned()
            result.series = collector.series
            result.cost = summarize_cost(
                collector.series,
                tokens_per_step=int(tokens_per_step),
                forward_only_seconds=_optional_call(
                    getattr(handle, "forward_only_latency", None)
                ),
            )
            result.probe_status = (
                ProbeStatus.COMPLETED
                if len(collector.series) == steps
                else ProbeStatus.FAILED
            )
            if result.probe_status is ProbeStatus.FAILED:
                result.detail = (
                    f"the probe recorded {len(collector.series)} of {steps} steps"
                )
            return result
        finally:
            # Always, even on an exception. A probe that damaged the chain it
            # was measuring would corrupt every event after it.
            if handle is not None:
                undock = getattr(handle, "undock", None)
                if callable(undock):
                    undock()
            self._restore(snapshot)


def _optional_call(reader: Callable[[], float] | None) -> float | None:
    if reader is None:
        return None
    try:
        return float(reader())
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None


def rung_index(horizon: int, rungs: Sequence[int]) -> int:
    """Which rung a horizon is, for the per-rung common-random-number seed.

    The seed is `candidate_generator_seed + rung_index`, so every rung of an
    event draws different text while every candidate AT a rung draws the same
    text. That pairing is the whole basis of the drop.
    """
    try:
        return list(int(r) for r in rungs).index(int(horizon))
    except ValueError as exc:
        raise ValueError(
            f"{horizon} is not one of the rungs {list(rungs)}"
        ) from exc
