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

from . import representation_probe
from .activation_capture import ActivationCapture
from .capability_probe import SetScore, as_row_block as capability_row_block
from .chunk_journal import ChunkJournal
from .cost_model import decompose_memory, memory_trace, memory_trace_point
from .features import derive
from .health import assess, assess_recovery
from .row_contract import (
    CAPABILITY_POOLED_SET as CAPABILITY_POOLED_SET_NAME,
    MeasurementStatus,
    capability_sets_for_horizon,
    representation_is_scheduled,
    unmeasurable_capability_observation,
    unmeasurable_representation_observation,
    unscheduled_capability_observation,
    unscheduled_representation_observation,
)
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
    #: How far the dock actually moved the output, not merely whether it moved
    #: too far (L7). The boolean is a VERDICT; this is the MEASUREMENT. Without
    #: it a candidate sitting on the tolerance edge and one at exactly zero
    #: deviation are the same row, and the distance between them -- which is
    #: the whole content of "function-preserving" -- is unrecoverable.
    identity_deviation: dict[str, Any] = field(default_factory=dict)
    constructed: bool = True
    cost: dict[str, Any] = field(default_factory=dict)
    memory: dict[str, Any] | None = None
    #: The section 6.4 four-point trace. Its reason for existing is the fourth
    #: point: a probe that does not give the memory back corrupts every event
    #: after it, and nothing else in the line would notice.
    memory_trace: dict[str, Any] = field(default_factory=dict)
    #: The section 6.7 seal: which chunks this probe made durable as it ran.
    #: Present even on a probe that died, because that is the probe whose
    #: chunks are the only record of what it measured.
    chunk_seal: dict[str, Any] = field(default_factory=dict)
    capability: dict[str, Any] = field(default_factory=dict)
    representation: dict[str, Any] = field(default_factory=dict)
    detail: str = ""

    def as_probe_block(self) -> dict[str, Any]:
        block = self.series.as_probe_block()
        block.update(
            {
                "probe_status": self.probe_status,
                "steps_requested": int(self.steps_requested),
                "crn_base_loss_series": list(self.base_loss_series),
                "dock_time_loss": self.dock_time_loss,
                "identity_preserved": self.identity_preserved,
                "identity_deviation": dict(self.identity_deviation),
                "attached_loss_source": "island_only_optimizer",
                "chunk_seal": dict(self.chunk_seal),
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


def _identity_deviation(handle: Any) -> dict[str, Any]:
    """The magnitude behind the identity verdict, when the handle offers one.

    Duck-typed and forgiving: a dock that cannot report a deviation is not an
    error, and the row says so rather than implying a measured zero. The
    distinction matters -- `max_abs = 0.0` means the dock was proved exact,
    while an absent block means nobody looked.
    """
    reader = getattr(handle, "identity_deviation", None)
    if not callable(reader):
        return {
            "status": MeasurementStatus.NOT_MEASURABLE.value,
            "reason": "the dock handle reports no identity deviation",
        }
    try:
        payload = reader()
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        return {
            "status": MeasurementStatus.NOT_MEASURABLE.value,
            "reason": f"the dock handle raised while reporting deviation: {exc!r}",
        }
    if payload is None:
        return {
            "status": MeasurementStatus.NOT_MEASURABLE.value,
            "reason": "the dock handle returned no deviation",
        }
    try:
        values = dict(payload)
    except (TypeError, ValueError):
        return {
            "status": MeasurementStatus.NOT_MEASURABLE.value,
            "reason": "the dock handle returned a deviation that is not a mapping",
        }
    block: dict[str, Any] = {"status": MeasurementStatus.MEASURED.value, "reason": ""}
    for key in ("max_abs", "mean_abs", "relative", "tolerance"):
        block[key] = _optional_float(values.get(key))
    return block


def _optional_float(value: Any) -> float | None:
    """A reported number, or None when nothing was reported.

    None rather than NaN here because this block is scalar, not a series: the
    row contract's absent state carries the reason alongside it, so there is
    nothing for a NaN to say that the status does not already say better.
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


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

    Three collaborators below are REQUIRED rather than optional, and it is
    worth saying why, because every one of them would work as a default of
    `None`. They are the families of sections 5.D, 5.E and 5.F, and they can
    only be read while the candidate is DOCKED -- once `probe` returns, the
    base has been restored and there is no longer a block to look at. A
    default would therefore not degrade the row, it would silently delete a
    third of what the probe exists to collect, and the run would look
    complete. So the composition root has to name them.

        activation_sample: given the docked handle AND the fixed diagnostic
            batch, returns the block's `(input, output)` on that batch, or
            `None` when the handle cannot produce one.
        diagnostic_batch: the batch of section 9.6, drawn once per tour and
            identical for every candidate in it. Required rather than left to
            the sampler's closure: a sample read on the step's own training
            text would move because the block changed AND because its input
            changed, and no later analysis can separate the two.
        score_capability: given the docked handle and the set names scheduled
            at this horizon, returns one `SetScore` per set.
        read_memory: peak reserved, parameter and optimizer-state bytes for
            this candidate's scope, so the one opaque peak can be split. It is
            called at each of the four section 6.4 moments, not once, and it
            carries one obligation the runner cannot check: **the peak must be
            reset by the reader at probe start, once per probe.** A
            `max_memory_allocated` read with no reset is monotonic over the
            whole PROCESS, so every candidate after the event's biggest one
            reports that candidate's peak -- the field is filled, the number
            is wrong, and the row validates.
        read_allocated_bytes: currently allocated device bytes, read once per
            step. Optional, unlike the three below it, and for a reason worth
            stating: its absence is VISIBLE. A missing reader produces a series
            of non-finite values that any reader of the row can see, rather
            than a family that quietly reports nothing.
        side_store: the section 6.2 content-addressed store. Optional only so
            that unit tests can run without a filesystem; a real run MUST
            supply one, because without it the large capability sets' per-pair
            records cannot be kept and the row falls back to recording their
            absence. The composition root supplies it.
        diagnostic_batch: see above. The composition root MUST draw it once
            per tour with `base_seed + 900000000 + chain_index` and hand the
            SAME object to every candidate in the tour. A batch drawn per
            candidate would still produce a full capture series, and every
            number in it would be incomparable to every other candidate's.
        activation_sample (again, on cost): the sampler runs a forward pass
            per capture point. It MUST run under `no_grad`, in eval mode, and
            restore the network's training flag -- the library's own
            `EvalDriver` is the precedent. A sampler that advances the RNG or
            leaves the module in eval would change the very run it is
            observing, and the row would record a probe that no longer exists.
            The runner cannot check this; the root proves it with a fixed-seed
            segment whose loss curve is bit-identical with capture on and off.
        run_steps: trains the island. It is called with `steps`, `crn_seed`,
            `on_progress` AND `pre_projection_observer`, and the composition
            root's implementation MUST attach the latter to the train loop's
            `pre_projection_observer` attribute. Forgetting it does not raise
            and does not fail a row -- it silently empties one series, which is
            this line's recurring defect exactly. `test_probe_runner` asserts
            the runner passes it; only the root can prove it lands.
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
        activation_sample: Callable[[Any, Any], Any],
        diagnostic_batch: Any,
        score_capability: Callable[..., Sequence[SetScore]],
        read_memory: Callable[[], Mapping[str, int]],
        read_allocated_bytes: Callable[[], float] | None = None,
        chunk_manifest: Any | None = None,
        base_arm: BaseArm | None = None,
        side_store: Any = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._dock = dock
        self._capture = capture
        self._restore = restore
        self._run_steps = run_steps
        self._base_forward = base_forward
        self._base_fingerprint = base_fingerprint
        self._activation_sample = activation_sample
        self._diagnostic_batch = diagnostic_batch
        self._score_capability = score_capability
        self._read_memory = read_memory
        self._read_allocated_bytes = read_allocated_bytes
        self._chunk_manifest = chunk_manifest
        self._base_arm = base_arm if base_arm is not None else BaseArm()
        self._side_store = side_store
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
        # AFTER the snapshot, so the snapshot's own copies sit in the baseline
        # and the candidate is not billed for the instrument that made it safe
        # to probe -- the rule section 6.3 applies to step time, applied here.
        trace_points = [memory_trace_point("before_dock", self._read_memory_raw())]
        handle = None
        # Hoisted so the `finally` can reach them. The tail flush has to
        # happen on the way out even when the way out is an exception: a clean
        # death that discarded everything since the last chunk boundary would
        # make section 6.7's worst-case claim false.
        journal: ChunkJournal | None = None
        collector: StepSeriesCollector | None = None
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
                # A block that never existed cannot be looked at. That is a
                # fact about the candidate, and the row says so in those words
                # rather than carrying an empty family that reads like a skip.
                unbuilt = f"the candidate did not construct: {result.detail}"
                # No dock, so there is nothing to hold and nothing to run.
                # Those two points keep their places with their reason rather
                # than shortening the trace, which would read as a probe that
                # measured less. `after_restore` is NOT skipped: a dock that
                # raised partway can still have left bytes behind, and that is
                # a leak worth catching precisely because the candidate is
                # about to be recorded as a harmless failure.
                for name in ("after_dock", "peak"):
                    trace_points.append(memory_trace_point(name, None, unbuilt))
                result.capability = self._capability_block(
                    horizon=steps, handle=None, reason=unbuilt
                )
                result.representation = self._representation_block(
                    horizon=steps, handle=None, reason=unbuilt, captures=()
                )
                return result

            trace_points.append(
                memory_trace_point("after_dock", self._read_memory_raw())
            )
            result.identity_preserved = bool(handle.identity_preserved())
            result.identity_deviation = _identity_deviation(handle)
            result.dock_time_loss = float(base_series[0]) if base_series else None

            # Step 0 is post-dock and pre-first-update, so it cannot come
            # from the per-step callback: that fires only after a step has
            # happened. It is the baseline every later capture is a
            # displacement from, and the runner is the only place it exists.
            capture = ActivationCapture(
                horizon=steps,
                sampler=self._activation_sample,
                diagnostic_batch=self._diagnostic_batch,
                store=self._side_store,
            )
            capture.capture(0, handle)

            journal = ChunkJournal(  # noqa: F841 -- read in the `finally`
                candidate_id=str(candidate_id),
                horizon=steps,
                crn_seed=int(crn_seed),
                store=self._side_store,
                manifest=self._chunk_manifest,
            )
            collector = StepSeriesCollector(
                island_parameters=handle.island_parameters,
                layer_parameters=handle.layer_parameters,
                gate_value=handle.gate_value,
                optimizer_metrics=getattr(handle, "optimizer_metrics", None),
                scheduled_capture=lambda step: capture.capture(step, handle),
                chunk_journal=journal,
                allocated_bytes=self._read_allocated_bytes,
                clock=self._clock,
            )
            collector.start()
            # TWO hooks, not one, and both are required. `on_progress` fires
            # after the optimizer has stepped and the gates have been clamped;
            # `pre_projection_observer` fires inside the step, while the gate
            # still holds what the optimizer pushed it to. An injected
            # `run_steps` that forwards only the first collects a gate series
            # that can never show a block straining against its own admission
            # boundary -- and it would look complete.
            self._run_steps(
                steps=steps,
                crn_seed=int(crn_seed),
                on_progress=collector,
                pre_projection_observer=collector.observe_pre_projection,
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
            # Everything below is read while the candidate is STILL DOCKED.
            # After the `finally` the base is back and the block is gone, so
            # there is exactly one place these can be taken and this is it.
            peak_reading = self._read_memory_raw()
            trace_points.append(memory_trace_point("peak", peak_reading))
            result.memory = self._memory_block(peak_reading)
            result.capability = self._capability_block(
                horizon=steps, handle=handle, reason=""
            )
            result.representation = self._representation_block(
                horizon=steps,
                handle=handle,
                reason="",
                captures=capture.points,
                sample=capture.last_sample,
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
            # The fourth point, and the reason the trace exists. Taken here
            # because only after the restore does the difference from
            # `before_dock` mean "what this probe failed to give back".
            if journal is not None and collector is not None:
                journal.flush_tail(collector.series, len(collector.series.loss))
                result.chunk_seal = journal.seal(len(collector.series.loss))
            elif journal is not None:
                result.chunk_seal = journal.seal(0)
            if not any(point["point"] == "after_restore" for point in trace_points):
                trace_points.append(
                    memory_trace_point("after_restore", self._read_memory_raw())
                )
            result.memory_trace = memory_trace(trace_points)

    # -- the families that can only be read while docked -------------------

    def _read_memory_raw(self) -> Mapping[str, Any] | None:
        """One reading, or `None` when the reader cannot answer.

        Called at each of the four section 6.4 moments rather than once. Same
        reader, four calls: four separate collaborators would be four things
        the composition root could wire inconsistently.
        """
        try:
            raw = self._read_memory()
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return None
        return raw or None

    def _memory_block(self, raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """The section 5.D memory decomposition for this candidate's scope.

        One opaque peak is three different things, and only the split tells a
        block that is expensive to hold apart from one that is expensive to
        run. Returns `None` when the reader cannot answer, which the cost
        block then reports as not-measurable rather than as a zero.
        """
        if not raw:
            return None
        return decompose_memory(
            peak_reserved_bytes=int(raw.get("peak_reserved_bytes", 0)),
            parameter_bytes=int(raw.get("parameter_bytes", 0)),
            optimizer_state_bytes=int(raw.get("optimizer_state_bytes", 0)),
        )

    def _capability_block(
        self, *, horizon: int, handle: Any, reason: str
    ) -> dict[str, Any]:
        """Score the minimal-pair sets this horizon schedules.

        The horizon decides, not the caller: the schedule lives in the row
        contract, which is also what refuses a row that skipped a set, so the
        scorer cannot be asked for a different set of sets than the contract
        will look for.
        """
        scheduled = capability_sets_for_horizon(horizon)
        if not scheduled:
            return unscheduled_capability_observation(horizon)
        if handle is None:
            return unmeasurable_capability_observation(
                reason or "no docked candidate to score"
            )
        names = tuple(
            name for name in scheduled if name != CAPABILITY_POOLED_SET_NAME
        )
        try:
            scores = list(self._score_capability(handle=handle, set_names=names))
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            return unmeasurable_capability_observation(
                f"the capability scorer failed: {type(exc).__name__}: {exc}"
            )
        if not scores:
            return unmeasurable_capability_observation(
                "the capability scorer returned no sets"
            )
        return capability_row_block(
            scores, store_large_pairs=self.store_large_pairs
        )

    def store_large_pairs(self, set_name: str, records: Sequence[Any]) -> Any:
        """Put a large set's per-pair records in the side store (section 6.2).

        Public because it is a collaborator boundary, not an internal: it is
        handed to `capability_probe.as_row_block`, which decides by set size
        which records to route here. A leading underscore would have said
        "nobody outside calls this", which is not true.

        Returns whatever the row should carry in their place. With no store
        injected the records cannot be kept, and the row says so rather than
        going quiet -- `as_row_block` handles that case, and this method is
        only reached when a store exists.
        """
        if self._side_store is None:
            return {
                "status": MeasurementStatus.NOT_MEASURABLE.value,
                "reason": "no side store was injected into the probe runner",
            }
        payload = [record.as_dict() for record in records]
        ref = self._side_store.put(
            payload,
            schema_id=f"capability_pairs/{set_name}",
            shape=(len(payload),),
            dtype="record",
        )
        return ref.as_row_value()

    def _representation_block(
        self,
        *,
        horizon: int,
        handle: Any,
        reason: str,
        captures: Sequence[dict[str, Any]],
        sample: Any = None,
    ) -> dict[str, Any]:
        """What the block did to its input, plus where the matrices went.

        The three scalars stay in the row where a human can read them. The
        matrices they were read off go to the store, and `captures` is how the
        row proves the section 9.6 schedule actually ran -- a family that
        reports a cosine and no captures is a family that measured once and
        called it a series.
        """
        block = self._representation_reading(
            horizon=horizon, handle=handle, reason=reason, sample=sample
        )
        block["captures"] = [dict(point) for point in captures]
        return block

    def _representation_reading(
        self, *, horizon: int, handle: Any, reason: str, sample: Any = None
    ) -> dict[str, Any]:
        if not representation_is_scheduled(horizon):
            return unscheduled_representation_observation(horizon)
        if handle is None:
            return unmeasurable_representation_observation(
                reason or "no docked candidate to sample"
            )
        if sample is not None:
            # The final capture point's own matrices. Reading the headline off
            # the SAME bytes the row references makes the cosine recomputable
            # by anyone holding the store, rather than a number that has to be
            # taken on trust -- and it drops one forward pass. A fresh sample
            # is taken only when every capture point failed.
            block_input, block_output = sample
            return representation_probe.measure(
                block_input, block_output
            ).as_row_block()
        try:
            sample = self._activation_sample(handle, self._diagnostic_batch)
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            return unmeasurable_representation_observation(
                f"the activation sampler failed: {type(exc).__name__}: {exc}"
            )
        if not sample:
            return unmeasurable_representation_observation(
                "the handle produced no activation sample"
            )
        block_input, block_output = sample
        return representation_probe.measure(block_input, block_output).as_row_block()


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
