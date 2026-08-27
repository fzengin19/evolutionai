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

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


#: The two states a reported loss can be in. Strings rather than a bare bool
#: because a third state (a step the loop never reached) is foreseeable, and a
#: bool would have to be widened later with rows already written under it.
STEP_MEASURED = "measured"
STEP_DISCARDED = "discarded"

#: What a step records when the engine reported no observation at all -- an
#: older library, or a loop that never populated `extras`. Recorded as an
#: explicit absence rather than defaulted to "measured", because defaulting to
#: the optimistic reading is how a silent gap becomes a confident wrong number.
NO_ENGINE_OBSERVATION = "the engine reported no step observation"

#: Where a learning-rate reading came from. `LR_FROM_OPTIMIZER` is the eta the
#: optimizer actually applied; `LR_FROM_HOOK` is the train loop's scheduled
#: value, correct only when a schedule is attached; `LR_UNAVAILABLE` means
#: neither could be read and the entry is not a measurement.
LR_FROM_OPTIMIZER = "optimizer"
LR_FROM_HOOK = "progress_hook"
LR_UNAVAILABLE = "unavailable"

#: The key the schedule-free optimizer reports its applied eta under, and the
#: key it reports its X/Z relative distance under. Both come out of ONE
#: `state_metrics()` call: the accessor costs a host sync, so asking it twice
#: per step would double a cost the protocol already measured and accepted.
OPTIMIZER_LR_KEY = "current_lr"
OPTIMIZER_DISTANCE_KEY = "xz_rel_dist"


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

    # --- what the step actually DID (protocol section 2.5, E1) ------------
    # `loss` is the number the loop reported and nothing more. The loop
    # returns a bare 0.0 from four different abort paths, so on its own that
    # number cannot be told apart from a genuine zero -- and a candidate that
    # poisoned every window would read as the best in the pool. These series
    # carry the missing half: whether the number is a MEASUREMENT.
    loss_status: list[str] = field(default_factory=list)
    step_abort_reason: list[str] = field(default_factory=list)
    window_tokens: list[float] = field(default_factory=list)

    # --- how violent the step was (E2/E3) --------------------------------
    # The guard returns `max_norm` when it clips, so the true magnitude of a
    # violent step used to be destroyed exactly when it mattered.
    grad_pre_clip_norm: list[float] = field(default_factory=list)
    grad_clipped: list[float] = field(default_factory=list)
    grad_finite: list[float] = field(default_factory=list)
    grad_observation_reason: list[str] = field(default_factory=list)

    # --- the gate before it was clamped back into range (E4) -------------
    gate_pre_projection: list[float] = field(default_factory=list)

    # --- what the observer itself cost (L3) ------------------------------
    # `step_seconds` used to run from the START of one callback to the START
    # of the next, which charged every candidate for the PREVIOUS callback's
    # own reductions and host syncs. A deeper candidate emits more per-layer
    # reductions, so the bias tracked depth -- the very structure being
    # ranked. These two series separate the training step from the instrument.
    #
    # The split is honest but not total: the engine's pre-projection gate read
    # (E4) happens INSIDE the effective step, where this clock cannot reach it.
    # `observer_seconds` accounts for the callback and nothing else.
    observer_seconds: list[float] = field(default_factory=list)

    # --- where the memory went, step by step (L10) -----------------------
    # The probe-level peak says how much was held at the worst moment; it
    # cannot say WHEN, or whether the number was climbing all the way. This is
    # a counter read -- no host synchronisation and no allocator state
    # mutated. Per-step PEAK is deliberately absent: it would need a peak
    # reset every step, and that mutates global allocator state inside the
    # very segment being measured, which is the class of bug the library's own
    # evaluator documents for the global RNG.
    allocated_bytes: list[float] = field(default_factory=list)

    # --- weight and update dynamics (L2) ---------------------------------
    # Protocol section 5.E promises these and nothing measured them, so they
    # could not even be derived offline: no series carried weight state at all.
    #
    # WHICH WEIGHTS: on the schedule-free path the progress hook fires after
    # `train_point` has restored `p.data`, so what is observed is the AVERAGED
    # iterate X, not the fast iterate Z. That is a legitimate thing to measure
    # and a dangerous thing to leave unlabelled, so it is labelled here: these
    # series describe X's motion.
    island_weight_norm: list[float] = field(default_factory=list)
    island_distance_from_init: list[float] = field(default_factory=list)
    island_update_norm: list[float] = field(default_factory=list)
    update_to_weight_ratio: list[float] = field(default_factory=list)
    #: NOT the same instrument as `grad_pre_clip_norm`. The callback fires
    #: after the optimizer has stepped, so this numerator is the APPLIED
    #: gradient: token-normalized and already clipped. `grad_pre_clip_norm`
    #: is what the guard saw BEFORE the leash. Joining the two as one series
    #: would compare a measurement taken before a transformation with one
    #: taken after it.
    grad_to_weight_ratio: list[float] = field(default_factory=list)

    # --- which instrument reported the learning rate (L1) ----------------
    # On the scheduled path the progress hook's `lr` is correct. On the
    # schedule-free path it is a confident `0.0` while a non-zero eta is
    # applied, so the optimizer's own reading is the only true one. Two
    # different instruments must not arrive as one anonymous series.
    lr_source: list[str] = field(default_factory=list)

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
            "loss_status_series": list(self.loss_status),
            "step_abort_reason_series": list(self.step_abort_reason),
            "window_tokens_series": list(self.window_tokens),
            "grad_pre_clip_norm_series": list(self.grad_pre_clip_norm),
            "grad_clipped_series": list(self.grad_clipped),
            "grad_finite_series": list(self.grad_finite),
            "grad_observation_reason_series": list(self.grad_observation_reason),
            "gate_pre_projection_series": list(self.gate_pre_projection),
            "observer_seconds_series": list(self.observer_seconds),
            "lr_source_series": list(self.lr_source),
            "island_weight_norm_series": list(self.island_weight_norm),
            "island_distance_from_init_series": list(self.island_distance_from_init),
            "island_update_norm_series": list(self.island_update_norm),
            "update_to_weight_ratio_series": list(self.update_to_weight_ratio),
            "grad_to_weight_ratio_series": list(self.grad_to_weight_ratio),
            "allocated_bytes_series": list(self.allocated_bytes),
        }

    def measured_steps(self) -> int:
        """How many steps produced a real measurement.

        A probe whose loss curve is entirely discarded steps is a finding, not
        a good candidate, and a reader needs one number to see that.
        """
        return sum(1 for status in self.loss_status if status == STEP_MEASURED)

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
            ("loss_status", self.loss_status),
            ("step_abort_reason", self.step_abort_reason),
            ("window_tokens", self.window_tokens),
            ("grad_pre_clip_norm", self.grad_pre_clip_norm),
            ("grad_clipped", self.grad_clipped),
            ("grad_finite", self.grad_finite),
            ("grad_observation_reason", self.grad_observation_reason),
            ("gate_pre_projection", self.gate_pre_projection),
            ("observer_seconds", self.observer_seconds),
            ("lr_source", self.lr_source),
            ("island_weight_norm", self.island_weight_norm),
            ("island_distance_from_init", self.island_distance_from_init),
            ("island_update_norm", self.island_update_norm),
            ("update_to_weight_ratio", self.update_to_weight_ratio),
            ("grad_to_weight_ratio", self.grad_to_weight_ratio),
            ("allocated_bytes", self.allocated_bytes),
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
        optimizer_metrics: an optional callable returning the optimizer's
            own telemetry mapping -- typically `state_metrics()`. ONE callable
            returning the whole mapping rather than one per number, because
            that accessor costs a host sync: asking it separately for the
            relative distance and for the applied learning rate would pay
            twice per step for a single reading. Optional because not every
            optimizer exposes one, and a missing signal is recorded as absent
            rather than as zero.
        chunk_journal: the section 6.7 journal, told about every step so it
            can flush a whole chunk when one has accumulated. Absent, the
            probe's measurements only become durable when its row is sealed --
            which is what section 9.6 exists to stop.
        allocated_bytes: currently allocated device bytes, read once per step.
            Absent yields a non-finite value and never a zero -- a zero there
            would read as a probe that used no memory.
        scheduled_capture: called with the completed step index on every step,
            inside the observer's own billing window. It decides for itself
            whether this step is on the section 9.6 schedule; the collector
            does not know the schedule and must not, because a collector that
            knew it would be a second place for it to drift.
        clock: injected so the step-time series is testable without sleeping.
    """

    def __init__(
        self,
        *,
        island_parameters: Callable[[], Sequence[Any]],
        layer_parameters: Callable[[], Sequence[Sequence[Any]]],
        gate_value: Callable[[], float],
        optimizer_metrics: Callable[[], Any] | None = None,
        scheduled_capture: Callable[[int], None] | None = None,
        chunk_journal: Any | None = None,
        allocated_bytes: Callable[[], float] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._island_parameters = island_parameters
        self._layer_parameters = layer_parameters
        self._gate_value = gate_value
        self._optimizer_metrics = optimizer_metrics
        self._scheduled_capture = scheduled_capture
        self._chunk_journal = chunk_journal
        self._allocated_bytes = allocated_bytes
        self._clock = clock
        self.series = StepSeries()
        self._last_tick: float | None = None
        #: When the previous callback FINISHED. The step's own duration runs
        #: from here to the start of the next callback, which is what keeps
        #: the instrument's cost off the candidate's bill.
        self._last_release: float | None = None
        #: At most one buffered pre-projection reading, produced by
        #: `observe_pre_projection` and consumed on the same step.
        self._pre_projection_gate: list[float] = []
        #: The island's weights at dock time and at the end of the previous
        #: step. Detached copies, island only -- the base is frozen and
        #: copying it would cost more than the whole probe.
        self._init_weights: list[Any] | None = None
        self._previous_weights: list[Any] | None = None

    def start(self) -> None:
        """Mark the beginning of the first step."""
        now = self._clock()
        self._last_tick = now
        self._last_release = now
        # Dock time. `distance_from_init` is measured against THIS, so the
        # first step's update is a real reading rather than a NaN placeholder.
        self._init_weights = _snapshot(self._island_parameters())
        self._previous_weights = self._init_weights

    def __call__(self, snapshot: Any) -> None:
        """The progress-hook callback. One call per effective step.

        Deliberately total: it records something for every series on every
        step, so alignment cannot drift. A quantity that cannot be read right
        now is recorded as a non-finite value, which the feature math already
        treats as unmeasurable -- never as a zero, which would read as a dead
        gradient.
        """
        now = self._clock()
        # From the END of the previous callback, so the step is billed for
        # itself and not for the instrument that watched the step before it.
        elapsed = now - self._last_release if self._last_release is not None else 0.0
        self._last_tick = now

        metrics = self._read_optimizer_metrics()
        self.series.loss.append(float(getattr(snapshot, "loss", float("nan"))))
        self._record_learning_rate(snapshot, metrics)
        self.series.step_seconds.append(float(elapsed))
        self.series.island_grad_rms.append(_grad_rms(self._island_parameters()))
        self.series.island_layer_grad_rms.append(
            [_grad_rms(layer) for layer in self._layer_parameters()]
        )
        self.series.gate_value.append(_safe_float(self._gate_value))
        self.series.optimizer_relative_distance.append(
            _as_float(metrics.get(OPTIMIZER_DISTANCE_KEY)) if metrics else float("nan")
        )
        self.series.allocated_bytes.append(_safe_float(self._allocated_bytes))
        self._record_weight_dynamics()
        self._record_engine_observation(getattr(snapshot, "extras", None))
        # The section 9.6 pictures are taken HERE, inside the window the
        # observer is billed for, and not from a second callback chained after
        # this one. A capture running after `_last_release` is set would land
        # in the NEXT step's `step_seconds` -- which is the exact bug L3 was
        # opened for, reintroduced by a capture that looks entirely separate.
        if self._scheduled_capture is not None:
            self._scheduled_capture(len(self.series.loss))
        # Section 6.7. In the SAME billed window, for the same reason: a flush
        # that ran after the release would land in the next step's step time,
        # which is the defect L3 was opened for. It is cheap on the steps that
        # are not chunk boundaries -- one comparison.
        if self._chunk_journal is not None:
            self._chunk_journal.observe(self.series, len(self.series.loss))
        # Last, so it covers everything above it.
        self.series.observer_seconds.append(float(self._clock() - now))
        self._last_release = self._clock()

    def _record_weight_dynamics(self) -> None:
        """How far the island's weights actually moved, and for what.

        Loss says whether a candidate improved; these say whether it MOVED,
        which stops explaining itself once a chain is deep. A block whose loss
        falls while its weights barely travel is doing something different
        from one that is being dragged across the space, and the row could not
        previously tell them apart.

        Cost, stated rather than hoped: one squared-sum reduction and one host
        sync per parameter tensor per step, over the ISLAND only. The same
        order as the per-layer gradient series the protocol already measured
        and accepted, and it is bounded by the candidate parameter band.
        """
        current = list(self._island_parameters())
        weight_sq = _param_square_sum(current)
        weight_norm = math.sqrt(weight_sq) if weight_sq == weight_sq else float("nan")
        self.series.island_weight_norm.append(weight_norm)
        self.series.island_distance_from_init.append(
            _distance(current, self._init_weights)
        )
        update = _distance(current, self._previous_weights)
        self.series.island_update_norm.append(update)
        self.series.update_to_weight_ratio.append(_ratio(update, weight_norm))
        grad_sq = _grad_square_sum(current)
        grad_norm = math.sqrt(grad_sq) if grad_sq == grad_sq else float("nan")
        self.series.grad_to_weight_ratio.append(_ratio(grad_norm, weight_norm))
        self._previous_weights = _snapshot(current)

    def _read_optimizer_metrics(self) -> dict:
        """The optimizer's telemetry for this step, read exactly once.

        A failure here is recorded as an absence, never propagated: a probe
        must not lose a whole candidate's data because one accessor raised.
        """
        if self._optimizer_metrics is None:
            return {}
        try:
            value = self._optimizer_metrics()
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return {}
        if isinstance(value, dict):
            return value
        try:
            return dict(value)
        except (TypeError, ValueError):
            return {}

    def _record_learning_rate(self, snapshot: Any, metrics: dict) -> None:
        """The rate that was APPLIED, and which instrument said so.

        The train loop's `lr` is authoritative only while a schedule is
        attached. On the schedule-free path the loop skips the LR clobber
        entirely and reports `0.0` for the whole segment while the optimizer
        applies a non-zero eta -- so recording the hook's value there would not
        leave a gap, it would store a confident wrong number, which is worse.
        The optimizer's own reading is preferred wherever it exists.
        """
        applied = _as_float(metrics.get(OPTIMIZER_LR_KEY)) if metrics else float("nan")
        if applied == applied:  # not NaN
            self.series.learning_rate.append(applied)
            self.series.lr_source.append(LR_FROM_OPTIMIZER)
            return
        hook_value = _as_float(getattr(snapshot, "lr", None))
        if hook_value == hook_value:
            self.series.learning_rate.append(hook_value)
            self.series.lr_source.append(LR_FROM_HOOK)
            return
        self.series.learning_rate.append(float("nan"))
        self.series.lr_source.append(LR_UNAVAILABLE)

    def _record_engine_observation(self, extras: Any) -> None:
        """Store what the engine reported about this step.

        Protocol section 2.5 grants the engine window on the condition that
        this line CONSUMES what it produces. An engine that reports the truth
        into a recorder which drops it would be this line's own recurring
        defect wearing a new costume -- the measurement taken and the record
        skipped -- so this method is the other half of that exception, not an
        optional convenience.

        Total, like the rest of the callback: every series gains exactly one
        entry, so alignment cannot drift.
        """
        values: dict[str, Any] = extras if isinstance(extras, dict) else {}

        committed = values.get("step_committed")
        reason = str(values.get("step_abort_reason", "") or "")
        if committed is None:
            # No observation at all. NOT the same as a discarded step, and not
            # the same as a clean one.
            self.series.loss_status.append(STEP_DISCARDED)
            self.series.step_abort_reason.append(NO_ENGINE_OBSERVATION)
        elif float(committed) >= 1.0:
            self.series.loss_status.append(STEP_MEASURED)
            self.series.step_abort_reason.append("")
        else:
            self.series.loss_status.append(STEP_DISCARDED)
            self.series.step_abort_reason.append(reason or "the engine gave no reason")

        self.series.window_tokens.append(_as_float(values.get("window_tokens")))
        self.series.grad_pre_clip_norm.append(
            _as_float(values.get("grad_pre_clip_norm"))
        )
        self.series.grad_clipped.append(_as_float(values.get("grad_clipped")))
        self.series.grad_finite.append(_as_float(values.get("grad_finite")))
        self.series.grad_observation_reason.append(
            str(values.get("grad_observation_reason", "") or "")
        )
        self.series.gate_pre_projection.append(
            self._pre_projection_gate.pop() if self._pre_projection_gate else float("nan")
        )

    def observe_pre_projection(self, step_idx: int) -> None:
        """The engine's pre-projection hook (E4).

        Called from inside the effective step, immediately before learnable
        gates are clamped back into range. It buffers ONE value, which the
        progress callback then consumes on the same step, so the two hooks stay
        step-aligned without either needing to know the other's schedule.
        """
        del step_idx
        self._pre_projection_gate.append(_safe_float(self._gate_value))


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


def _snapshot(parameters: Sequence[Any]) -> list[Any]:
    """Detached copies of the island's weights, for the next step to compare to.

    Copies rather than references: a reference would alias the live tensor and
    every "update" would measure exactly zero -- a bug that produces a clean,
    plausible, entirely wrong series.
    """
    copies: list[Any] = []
    for parameter in parameters:
        data = getattr(parameter, "detach", None)
        if data is None:
            continue
        try:
            copies.append(parameter.detach().clone())
        except (AttributeError, TypeError, RuntimeError):
            continue
    return copies


def _param_square_sum(parameters: Sequence[Any]) -> float:
    """Sum of squares over a parameter group, or NaN when nothing is readable."""
    total = 0.0
    seen = 0
    for parameter in parameters:
        try:
            total += float(parameter.detach().float().pow(2).sum().item())
        except (AttributeError, TypeError, RuntimeError):
            continue
        seen += 1
    return total if seen else float("nan")


def _grad_square_sum(parameters: Sequence[Any]) -> float:
    """Sum of squared gradients, or NaN when no parameter carries one."""
    total = 0.0
    seen = 0
    for parameter in parameters:
        grad = getattr(parameter, "grad", None)
        if grad is None:
            continue
        try:
            total += float(grad.detach().float().pow(2).sum().item())
        except (AttributeError, TypeError, RuntimeError):
            continue
        seen += 1
    return total if seen else float("nan")


def _distance(current: Sequence[Any], reference: Sequence[Any] | None) -> float:
    """Euclidean distance between two parameter groups.

    NaN when there is no reference or the two no longer line up. A dock that
    rebuilt its parameter list mid-probe is a finding; silently comparing
    mismatched tensors and reporting a number would hide it.
    """
    if reference is None or len(current) != len(reference):
        return float("nan")
    total = 0.0
    seen = 0
    for parameter, before in zip(current, reference):
        try:
            total += float(
                (parameter.detach().float() - before.float()).pow(2).sum().item()
            )
        except (AttributeError, TypeError, RuntimeError):
            continue
        seen += 1
    return math.sqrt(total) if seen else float("nan")


def _ratio(numerator: float, denominator: float) -> float:
    """A ratio, or NaN when the denominator carries no scale.

    A zero-norm island is not a ratio of zero, it is a question with no
    answer -- and the feature math reads NaN as unmeasurable, which is right.
    """
    if numerator != numerator or denominator != denominator or denominator == 0.0:
        return float("nan")
    return numerator / denominator


def _as_float(value: Any) -> float:
    """A reported number, or NaN when nothing was reported.

    NaN and not zero: the feature math already treats a non-finite entry as
    unmeasurable, while a zero would read as a real measurement of zero -- a
    dead gradient, an untouched gate, a step that cost nothing.
    """
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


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
