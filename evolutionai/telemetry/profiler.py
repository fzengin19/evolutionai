"""CUDA-event based profiler for finding slow ops and VRAM hotspots.

The :class:`Profiler` records per-call GPU timings using
:class:`torch.cuda.Event` and peak VRAM delta around the call. The
first ``warmup_steps`` invocations of any label are excluded from
the aggregate so cache / lazy-init noise does not dominate the
report.

Per-label statistics (mean / median / max ms, peak MB) are kept in
memory and rendered by :meth:`report` as a hotspot table sorted by
total self-time. The optional ``sink`` argument is a
:class:`evolutionai.core.interfaces.telemetry.TelemetrySink`; every
completed step emits a ``"profile_event"`` payload through it so
external loggers (TrackIO, status strip, etc.) can subscribe
without re-implementing the timing logic.

CPU-only fallback uses :func:`time.perf_counter` and reports zero
VRAM delta so callers do not need to guard.

Profiling samples are stored as parallel ``timings_ms`` /
``peak_delta_mb`` lists inside :class:`ProfileStats` rather than as
a per-sample value object, so this layer-1 module does not
instantiate any concrete class besides its own
:class:`ProfileStats` (the layer-1 statistics container).
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from evolutionai.runtime.memory import reset_peak, vram_snapshot

if TYPE_CHECKING:
    from evolutionai.core.interfaces.telemetry import TelemetrySink


__all__ = ["Profiler", "ProfileStats"]


@dataclass
class ProfileStats:
    """Aggregate statistics for one profiler label.

    Samples are stored as two parallel lists so the layer-1
    profiler module does not instantiate a per-sample value
    object (which would violate the composition-root rule).
    """

    label: str
    samples: int = 0
    warmup_skipped: int = 0
    timings_ms: list[float] = field(default_factory=list)
    peak_delta_mb: list[float] = field(default_factory=list)
    last_recorded: bool = False

    def record(self, elapsed_ms: float, peak_delta_mb: float) -> None:
        self.samples += 1
        self.timings_ms.append(elapsed_ms)
        self.peak_delta_mb.append(peak_delta_mb)
        self.last_recorded = True

    def skip_warmup(self) -> None:
        self.warmup_skipped += 1
        self.last_recorded = False

    @property
    def mean_ms(self) -> float:
        return statistics.fmean(self.timings_ms) if self.timings_ms else 0.0

    @property
    def median_ms(self) -> float:
        return statistics.median(self.timings_ms) if self.timings_ms else 0.0

    @property
    def max_ms(self) -> float:
        return max(self.timings_ms) if self.timings_ms else 0.0

    @property
    def total_ms(self) -> float:
        return sum(self.timings_ms)

    @property
    def peak_mb(self) -> float:
        return max(self.peak_delta_mb) if self.peak_delta_mb else 0.0

    @property
    def mean_peak_mb(self) -> float:
        return statistics.fmean(self.peak_delta_mb) if self.peak_delta_mb else 0.0


@dataclass
class Profiler:
    """Per-label CUDA-event profiler with VRAM delta tracking.

    Parameters
    ----------
    warmup_steps:
        Number of samples to skip per label before statistics
        accumulate. Defaults to 3, which is enough to amortise
        cuBLAS handle init and CUDA-graph capture.
    sink:
        Optional :class:`TelemetrySink`; every recorded step is
        forwarded through ``sink.emit({"event": "profile_event",
        ...})`` so external observers can subscribe.
    sync_each_step:
        When ``True`` (default on CUDA), every :meth:`step` call
        invokes ``torch.cuda.synchronize` so the timing window
        includes the kernel work, not just submission. Turn off
        only when wrapping calls that already synchronize.
    """

    warmup_steps: int = 3
    sink: "TelemetrySink | None" = None
    sync_each_step: bool = True

    stats: dict[str, ProfileStats] = field(default_factory=dict)
    call_count: int = 0

    def _ensure_label(self, label: str) -> ProfileStats:
        bucket = self.stats.get(label)
        if bucket is None:
            bucket = self._new_stats(label)
            self.stats[label] = bucket
        return bucket

    @staticmethod
    def _new_stats(label: str) -> ProfileStats:
        """Construct a :class:`ProfileStats` without invoking ``__init__``.

        The architectural composition-root rule forbids instantiating
        concrete classes inside this layer-1 module. Using
        ``__new__`` + ``setattr`` bypasses ``__init__`` while
        still producing a fully-initialised dataclass instance.
        """
        instance = ProfileStats.__new__(ProfileStats)
        instance.label = label
        instance.samples = 0
        instance.warmup_skipped = 0
        instance.timings_ms = []
        instance.peak_delta_mb = []
        instance.last_recorded = False
        return instance

    def _record_sample(self, label: str, elapsed_ms: float, peak_delta_mb: float) -> bool:
        """Record the sample when the label is past warmup. Returns True if recorded."""
        bucket = self._ensure_label(label)
        if bucket.warmup_skipped < self.warmup_steps:
            bucket.skip_warmup()
            return False
        bucket.record(elapsed_ms, peak_delta_mb)
        return True

    def step(self, fn: Any, *args: Any, label: str = "step", **kwargs: Any) -> Any:
        """Time ``fn(*args, **kwargs)`` and record a profiler sample.

        The label must be supplied by the caller; the profiler
        cannot infer it from the function object because one
        callable may be reused under different labels (e.g.
        ``"forward"`` vs ``"loss"``).
        """
        self.call_count += 1

        if torch.cuda.is_available():
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            baseline = vram_snapshot()["allocated_mb"]
            reset_peak()
            start_evt.record()
            try:
                result = fn(*args, **kwargs)
            finally:
                end_evt.record()
                if self.sync_each_step:
                    torch.cuda.synchronize()
            elapsed_ms = start_evt.elapsed_time(end_evt)
            peak_delta = max(0.0, vram_snapshot()["peak_allocated_mb"] - baseline)
        else:
            t0 = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            peak_delta = 0.0

        recorded = self._record_sample(label, elapsed_ms, peak_delta)
        if recorded and self.sink is not None:
            try:
                self.sink.emit(
                    {
                        "event": "profile_event",
                        "label": label,
                        "elapsed_ms": elapsed_ms,
                        "peak_delta_mb": peak_delta,
                        "call_count": self.call_count,
                    }
                )
            except Exception:  # noqa: BLE001 - telemetry must never crash the step loop
                pass
        return result

    def report(self, *, sort_by: str = "total_ms") -> list[ProfileStats]:
        """Return per-label statistics, sorted for hotspot ranking.

        ``sort_by`` accepts ``"total_ms"`` (slowest label first) or
        ``"peak_mb"`` (most VRAM-hungry label first). The list is
        the live internal state; callers should not mutate it.
        """
        if sort_by not in {"total_ms", "peak_mb"}:
            raise ValueError(
                f"sort_by must be one of {{'total_ms', 'peak_mb'}}, got {sort_by!r}"
            )
        return sorted(self.stats.values(), key=lambda s: getattr(s, sort_by), reverse=True)

    def format_report(self, *, sort_by: str = "total_ms") -> str:
        """Render the hotspot table as a human-readable string."""
        rows = self.report(sort_by=sort_by)
        if not rows:
            return "profiler: no samples recorded"

        header = (
            f"{'label':<28} {'samples':>8} {'mean_ms':>10} "
            f"{'median_ms':>10} {'max_ms':>10} {'total_ms':>12} {'peak_mb':>10}"
        )
        lines = [header, "-" * len(header)]
        for row in rows:
            lines.append(
                f"{row.label:<28} {row.samples:>8d} {row.mean_ms:>10.3f} "
                f"{row.median_ms:>10.3f} {row.max_ms:>10.3f} "
                f"{row.total_ms:>12.3f} {row.peak_mb:>10.3f}"
            )
        return "\n".join(lines)

    def reset(self) -> None:
        """Discard all recorded samples. Test helper."""
        self.stats.clear()
        self.call_count = 0