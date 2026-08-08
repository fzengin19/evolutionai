"""Graceful-stop sentinel file (faz11-12 plan D-B).

The web UI (and any operator tooling) requests a graceful stop by
atomically creating one file -- ``<run_dir>/STOP``. The runner's
existing ``stop_flag`` closure polls this class at the step boundary;
when the file appears the run takes the SAME exit path as a
pre-registered saturation stop: closing checkpoint + ``done`` event +
exit 0, resumable byte-exactly with ``--resume``.

Design constraints (master plan §A.6 D5): the command channel never
touches the model, the optimizer, or CUDA -- it is a filesystem flag
read at the step boundary. Polling is time-cached (at most one
``stat`` per ``poll_interval_s``) so a multi-thousand-step run pays
no measurable overhead. Once seen, the request LATCHES: deleting the
file mid-shutdown must not un-stop the run.

A leftover sentinel from a previous stop is cleared at launch via
:meth:`clear_stale` -- the operator just asked to run; a stale flag
must never brick the relaunch.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

STOP_SENTINEL_NAME = "STOP"


class StopSentinel:
    """Time-cached, latching reader of ``<run_dir>/STOP``."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        poll_interval_s: float = 1.0,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if poll_interval_s < 0:
            raise ValueError(
                f"poll_interval_s must be >= 0, got {poll_interval_s}"
            )
        self._path = Path(run_dir) / STOP_SENTINEL_NAME
        self._poll_interval_s = float(poll_interval_s)
        self._time_fn = time_fn
        self._latched = False
        # First requested() call always polls.
        self._last_poll: float | None = None

    @property
    def path(self) -> Path:
        return self._path

    def clear_stale(self) -> bool:
        """Delete a leftover sentinel at launch.

        Returns True when a stale file existed (the caller emits a
        telemetry event so the operator sees the cleared request).
        Resets the latch: this instance is reusable for the fresh run.
        """
        self._latched = False
        self._last_poll = None
        try:
            existed = self._path.exists()
            if existed:
                self._path.unlink()
            return existed
        except OSError:
            return False

    def requested(self) -> bool:
        """True when a stop has been requested (latching).

        Costs at most one ``stat`` per ``poll_interval_s``; between
        polls the cached answer is returned.
        """
        if self._latched:
            return True
        now = float(self._time_fn())
        if (
            self._last_poll is not None
            and now - self._last_poll < self._poll_interval_s
        ):
            return False
        self._last_poll = now
        try:
            self._latched = self._path.exists()
        except OSError:
            self._latched = False
        return self._latched
