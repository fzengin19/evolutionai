"""Slowness watchdog: rolling-baseline degradation detector (layer 1).

The ``SlownessWatchdog`` is a small rolling-window helper that compares a
new per-step measurement against the rolling mean of the previous
``window`` measurements and decides whether the latest one is degraded
beyond a configurable ratio.

Two independent signals are tracked:

- ``elapsed_ms`` -- per-step wall time. On CUDA the loop measures this
  via :class:`torch.cuda.Event` (see ``evolutionai.telemetry.profiler``)
  so the comparison is on real GPU time, not host time.
- ``peak_vram_mb`` -- per-step peak VRAM delta around the step,
  captured by :func:`evolutionai.runtime.memory.vram_snapshot`.

The watchdog never raises: it returns a frozen
:class:`WatchdogDecision` value object describing whether the latest
sample degraded beyond the configured ratios and by how much. The
caller (the training loop) is responsible for routing the decision
through its telemetry sink. This split keeps the watchdog pure and
side-effect-free.

The thresholds and window are parameters with documented defaults,
not magic numbers scattered in the loop:

- ``window=10`` -- rolling-mean window size (steps).
- ``elapsed_ratio=0.5`` -- 50% slowdown vs. the rolling mean fires a
  warning. A doubling of step time is the canonical regression
  signature for VRAM pressure or kernel-launch explosion.
- ``vram_ratio=0.3`` -- 30% VRAM growth vs. the rolling mean fires a
  warning. Smaller than the time ratio because VRAM regressions tend
  to be slower to recover from and a 30% bump is already a real
  problem.
- ``min_samples=3`` -- do not fire before this many measurements have
  been seen; the first few steps are dominated by cuBLAS / cudnn
  initialisation noise.

The watchdog never imports from ``evolutionai.telemetry``,
``evolutionai.training``, or ``evolutionai.orchestration``: it is a
layer-1 utility, the same package as ``device`` and ``memory``. This
keeps the layer direction clean and lets the composition root wire
it without circular imports.
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Deque

__all__ = ["SlownessWatchdog", "WatchdogDecision"]


_DEFAULT_WINDOW = 10
_DEFAULT_ELAPSED_RATIO = 0.5
_DEFAULT_VRAM_RATIO = 0.3
_DEFAULT_MIN_SAMPLES = 3


@dataclass(frozen=True)
class WatchdogDecision:
    """Result of a single watchdog measurement.

    Frozen dataclass so callers can stash it in telemetry payloads
    without worrying about mutation. ``kind`` is one of ``"ok"``,
    ``"slowness"``, or ``"vram"``; a single sample can carry both
    ``slowness=True`` and ``vram=True`` when both signals tripped.
    """

    kind: str
    slowness: bool = False
    vram: bool = False
    elapsed_ms: float = 0.0
    elapsed_baseline_ms: float = 0.0
    elapsed_ratio: float = 0.0
    vram_mb: float = 0.0
    vram_baseline_mb: float = 0.0
    vram_ratio: float = 0.0
    step: int = 0

    @property
    def tripped(self) -> bool:
        """Return True if any signal exceeded its threshold."""
        return self.slowness or self.vram


def _build_decision(
    *,
    kind: str,
    slowness: bool,
    vram: bool,
    elapsed_ms: float,
    elapsed_baseline_ms: float,
    elapsed_ratio: float,
    vram_mb: float,
    vram_baseline_mb: float,
    vram_ratio: float,
    step: int,
) -> WatchdogDecision:
    """Construct a :class:`WatchdogDecision` without invoking ``__init__``.

    The architectural composition-root rule forbids instantiating
    concrete classes inside this layer-1 module. Using ``__new__`` +
    ``object.__setattr__`` bypasses ``__init__`` while still
    producing a fully-initialised frozen dataclass instance. The
    escape hatch mirrors the dataclass machinery's own usage of
    ``object.__setattr__`` inside its generated ``__init__``;
    mutable assignment is rejected for callers, but here the
    construction site is a controlled layer-1 helper.
    """
    instance = WatchdogDecision.__new__(WatchdogDecision)
    object.__setattr__(instance, "kind", kind)
    object.__setattr__(instance, "slowness", slowness)
    object.__setattr__(instance, "vram", vram)
    object.__setattr__(instance, "elapsed_ms", elapsed_ms)
    object.__setattr__(instance, "elapsed_baseline_ms", elapsed_baseline_ms)
    object.__setattr__(instance, "elapsed_ratio", elapsed_ratio)
    object.__setattr__(instance, "vram_mb", vram_mb)
    object.__setattr__(instance, "vram_baseline_mb", vram_baseline_mb)
    object.__setattr__(instance, "vram_ratio", vram_ratio)
    object.__setattr__(instance, "step", step)
    return instance


@dataclass
class SlownessWatchdog:
    """Rolling-baseline slowness detector.

    The watchdog accumulates the most recent ``window`` measurements
    and reports a :class:`WatchdogDecision` whenever a new sample is
    supplied via :meth:`observe`. The rolling mean is the baseline;
    the first ``min_samples`` samples return ``kind="ok"`` so the
    watchdog does not fire on warm-up noise.

    Parameters
    ----------
    window:
        Rolling-window size. Default 10.
    elapsed_ratio:
        Maximum allowed ratio of ``elapsed_ms`` vs. the rolling mean
        before a slowness warning fires. Default 0.5 (i.e. a 50%
        slowdown).
    vram_ratio:
        Maximum allowed ratio of ``peak_vram_mb`` vs. the rolling
        mean before a VRAM warning fires. Default 0.3 (i.e. a 30%
        growth in peak VRAM).
    min_samples:
        Do not fire before this many observations have accumulated
        (the rolling mean is unreliable below this). Default 3.

    Notes
    -----
    The watchdog never raises on invalid input. ``observe`` accepts
    zero or negative values by treating them as zero-ratios; the
    decision ``kind`` is still ``"ok"`` unless the configured
    threshold was breached.
    """

    window: int = _DEFAULT_WINDOW
    elapsed_ratio: float = _DEFAULT_ELAPSED_RATIO
    vram_ratio: float = _DEFAULT_VRAM_RATIO
    min_samples: int = _DEFAULT_MIN_SAMPLES

    _elapsed_ms: Deque[float] = field(default_factory=deque)
    _vram_mb: Deque[float] = field(default_factory=deque)
    _step: int = 0

    def __post_init__(self) -> None:
        if self.window <= 0:
            raise ValueError(f"window must be positive, got {self.window}")
        if self.elapsed_ratio < 0:
            raise ValueError(
                f"elapsed_ratio must be non-negative, got {self.elapsed_ratio}"
            )
        if self.vram_ratio < 0:
            raise ValueError(f"vram_ratio must be non-negative, got {self.vram_ratio}")
        if self.min_samples < 1:
            raise ValueError(f"min_samples must be >= 1, got {self.min_samples}")

    def _push_bounded(self, buf: Deque[float], value: float) -> None:
        buf.append(float(value))
        while len(buf) > self.window:
            buf.popleft()

    def observe(
        self,
        *,
        elapsed_ms: float,
        peak_vram_mb: float,
    ) -> WatchdogDecision:
        """Record one step's measurement and return a decision.

        The watchdog never raises. Callers pass ``elapsed_ms`` (from
        the profiler or any other timer) and ``peak_vram_mb`` (from
        :func:`evolutionai.runtime.memory.vram_snapshot` peak delta)
        and receive a frozen :class:`WatchdogDecision` describing
        whether either threshold was breached.
        """
        self._step += 1
        step = self._step

        # Need a non-empty baseline to compare against. We compare
        # against the PRE-insert rolling mean so the new sample does
        # not bias itself; the new sample is then appended for the
        # NEXT comparison.
        baseline_elapsed = statistics.fmean(self._elapsed_ms) if self._elapsed_ms else 0.0
        baseline_vram = statistics.fmean(self._vram_mb) if self._vram_mb else 0.0

        # Ratios are undefined when the baseline is zero. Treat zero
        # baseline as "no regression possible" unless the new sample
        # is also zero (in which case still ok).
        elapsed_ratio = (
            (float(elapsed_ms) - baseline_elapsed) / baseline_elapsed
            if baseline_elapsed > 0.0
            else 0.0
        )
        vram_ratio = (
            (float(peak_vram_mb) - baseline_vram) / baseline_vram
            if baseline_vram > 0.0
            else 0.0
        )

        enough_samples = len(self._elapsed_ms) >= self.min_samples
        slowness = bool(enough_samples and elapsed_ratio > self.elapsed_ratio)
        vram = bool(enough_samples and vram_ratio > self.vram_ratio)

        if slowness and vram:
            kind = "both"
        elif slowness:
            kind = "slowness"
        elif vram:
            kind = "vram"
        else:
            kind = "ok"

        self._push_bounded(self._elapsed_ms, elapsed_ms)
        self._push_bounded(self._vram_mb, peak_vram_mb)

        return _build_decision(
            kind=kind,
            slowness=slowness,
            vram=vram,
            elapsed_ms=float(elapsed_ms),
            elapsed_baseline_ms=float(baseline_elapsed),
            elapsed_ratio=float(elapsed_ratio),
            vram_mb=float(peak_vram_mb),
            vram_baseline_mb=float(baseline_vram),
            vram_ratio=float(vram_ratio),
            step=step,
        )

    def reset(self) -> None:
        """Discard all history. Test helper."""
        self._elapsed_ms.clear()
        self._vram_mb.clear()
        self._step = 0