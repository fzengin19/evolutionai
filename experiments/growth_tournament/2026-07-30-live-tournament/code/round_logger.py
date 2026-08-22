"""G5 measurement round logger -- a wrapper around the saturation detector.

This module is the deliverable A of the G5 measurement SPEC: a
``SaturationDetector`` decorator that records one JSONL row per
round to ``<run_dir>/round_log.jsonl`` after delegating every call
to the wrapped detector.

The wrapper is **decision-transparent**: it must never change the
return value of ``should_grow``. The detector ONLY reports; it does
NOT adjust. The wrap is the seam through which the G5 harness
answers PREFLIGHT_PLAN §G5's questions without changing the engine.

Telemetry source: the wrapped object is the outer production trigger
(``GateAwareNaturalTrigger``) or the isolated CPU compatibility trigger
(``NaturalOrBackstopTrigger``). Both expose ``.natural`` and
``.last_trigger``; per-round verdicts come from ``wrapped.natural.latest``.

JSON-safe coercion is imported from the existing ``recorder.py`` helpers;
the round logger uses the same non-finite-float contract as tournament logs.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from evolutionai.core.interfaces.growth import SaturationDetector
from recorder import _json_safe, _safe_float


def _latest_telemetry(detector: Any) -> dict[str, Any]:
    """Read either the production property or a callable test seam."""
    latest = detector.latest
    if callable(latest):
        latest = latest()
    return dict(latest)


# ---------------------------------------------------------------------------
# Reason code derivation (per SPEC R1-8 / 3.2.1).
#
# The five reason codes are derived from a stable prefix of the
# detector's reason text. T3b in the test plan pins this table by
# driving the REAL detector into all five branches and asserting
# the code. If the reason string is ever reworded, T3b goes red --
# which is the intended coupling.
# ---------------------------------------------------------------------------
_REASON_CODE_TABLE: tuple[tuple[str, str], ...] = (
    ("only ", "insufficient_drops"),       # :236
    ("no positive drop seen yet this segment", "reference_not_positive"),  # :254 `[BUGFIX 2026-08-12]` reworded, see relative_slowdown_detector.py
    ("non-finite loss signal", "nonfinite_loss_signal"),
    ("non-finite loss ratio", "nonfinite_loss_signal"),
    ("still improving:", "still_improving"),  # :268
    ("loss has flattened", "grad_imbalance"),  # :276
    ("current loss drop is non-positive", "nonpositive_loss_drop"),
    ("newest Lego gate is not terminally open", "gate_closed"),
    ("gate inspection failed:", "gate_inspection_error"),
    # `[StallGrowTrigger 2026-08-22]` Verdicts published by the
    # stall&grow admission wrapper (PLAN_STALL_GROW_TRIGGER.md rev2).
    # The FIRE reason ("loss stalled Nx ... -- grow") never reaches the
    # table: `fired` is checked before prefixes and maps to ``fired``.
    ("gradient evidence mixed", "gradient_evidence_mixed"),
    ("loss stall ", "stall_accumulating"),
    ("broken run:", "hold_evidence_broken"),
)


def _classify_reason_code(reason: str | None, fired: bool) -> str:
    """Stable enum derived from the verbatim reason text.

    Returns one of the stable refusal/fire strings:
      ``insufficient_drops``, ``reference_not_positive``,
      ``still_improving``, ``grad_imbalance``, ``nonpositive_loss_drop``,
      ``gate_closed``, ``gate_inspection_error``, ``fired``,
      ``unclassified``.

    The ``fired`` flag is the source of truth for the fire branch
    (``:288``); the prefix table only covers the four refusal
    branches. An unmatched refusal string yields ``unclassified`` --
    it is counted, never silently dropped, never guessed.
    """
    if fired:
        return "fired"
    if not isinstance(reason, str) or not reason:
        return "unclassified"
    for prefix, code in _REASON_CODE_TABLE:
        if reason.startswith(prefix):
            return code
    return "unclassified"


# ---------------------------------------------------------------------------
# RoundLogger -- the wrapper.
# ---------------------------------------------------------------------------
class RoundLogger(SaturationDetector):
    """A decision-transparent wrapper that records one JSONL row per
    ``should_grow`` call.

    The wrapper:
      - forwards ``should_grow`` to the wrapped detector and returns
        its result unchanged;
      - forwards ``note_growth_event`` to the wrapped detector and
        resets the within-segment round counter;
      - reads per-round telemetry via
        ``wrapped.natural.latest`` (the outer trigger may be the
        canonical gate-aware trigger or the isolated CPU compatibility
        trigger; its inner detector is ``RelativeSlowdownDetector``);
      - records ``last_trigger`` from ``wrapped.last_trigger``
        (the natural-vs-backstop split);
      - flushes one row per call (the run may be killed; partial
        data must survive);
      - catches and counts write failures rather than propagating them
        in compatibility mode; production passes ``strict_io=True`` so
        an unobservable decision stops before the controller can commit it.

    The wrapper class is the seam. The harness installs it around
    the outer trigger after the driver's session build and before
    the controller loop, so the controller sees the wrapper where
    it used to see the underlying detector (no engine change).
    """

    def __init__(
        self,
        wrapped: SaturationDetector,
        *,
        run_dir: Path,
        log_filename: str = "round_log.jsonl",
        wall_clock: Callable[[], float] | None = None,
        strict_io: bool = False,
        shadow_metrics_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._wrapped = wrapped
        # `[SHADOW 2026-08-13]` Observation-only side channel: when set,
        # called once per round AFTER the admission decision is made, and
        # its dict lands in the row under the single "shadow" key. It has
        # ZERO influence on the decision path -- the point is to collect
        # candidate-signal telemetry (e.g. island grad RMS trends) on real
        # runs BEFORE designing any rule around them, instead of inventing
        # thresholds first and discovering they are noise-dominated later
        # (the failure mode of both the 2026-08-12 ratio tuning and the
        # earlier predictor-feasibility campaign). ``None`` (default) is
        # byte-identical to the previous behavior.
        self._shadow_metrics_fn = shadow_metrics_fn
        self._run_dir = Path(run_dir)
        self._log_filename = str(log_filename)
        self._path = self._run_dir / self._log_filename
        # Counters for the row scheme.
        self._round_index_global: int = 0
        self._round_index_in_segment: int = 0
        self._segment_index: int = 0
        self._round_rows_attempted: int = 0
        self._round_rows_written: int = 0
        # First-call wall clock is the reference; ``wall_clock_s`` is
        # monotonic seconds since that call, ``round_seconds`` is the
        # delta against the previous row.
        self._clock = wall_clock if wall_clock is not None else time.perf_counter
        # The historical G5 harness deliberately kept logging failures
        # non-fatal so it could measure the wrapper itself.  Production
        # runs use strict mode: an unobservable growth decision is unsafe
        # and must stop the run rather than silently continue.
        self._strict_io = bool(strict_io)
        self._wall_clock_zero: float | None = None
        self._previous_wall_clock: float | None = None
        # Telemetry of internal failures (per SPEC 3.3).
        self._write_failure_count: int = 0
        self._last_write_failure: str | None = None
        self._closed = False
        # First-call initialisation of the log file (parent mkdir). A
        # filesystem failure is part of the logger's failure budget in
        # compatibility mode; strict production mode stops immediately.
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001 -- logging must not stop training
            self._record_write_failure(exc)
            if self._strict_io:
                raise RuntimeError(
                    f"RoundLogger: cannot create log directory {self._path.parent}"
                ) from exc
        self._hydrate_from_existing_log()
        # The wrapper is installed immediately before the first growth
        # segment starts. Seed CUDA's high-water window here so the first
        # ``should_grow`` call reports that segment's peak rather than
        # allocations from the base/session construction.
        self._reset_peak_memory_stats()
        # File handle is opened on demand so the wrapper is safe
        # to construct before the run directory exists (the
        # ``_path.parent.mkdir`` above handles the directory).

    # -- access to the wrapped detector (for tests / debugging) --

    @property
    def wrapped(self) -> SaturationDetector:
        return self._wrapped

    @property
    def write_failure_count(self) -> int:
        return int(self._write_failure_count)

    @property
    def strict_io(self) -> bool:
        """Whether persistence failures are fail-stop for this logger."""
        return bool(self._strict_io)

    @property
    def last_write_failure(self) -> str | None:
        return self._last_write_failure

    @property
    def log_path(self) -> Path:
        return self._path

    # ``KosuADriver`` also reads these three pieces of trigger telemetry
    # when it writes ``event_log.jsonl``.  Forwarding them keeps the wrapper
    # a transparent replacement for the injected outer trigger, rather than
    # leaving the driver pointed at the unwrapped object.

    @property
    def natural(self) -> Any:
        # The production wrapped trigger is a GateAwareNaturalTrigger
        # (with ``.natural``) or a NaturalOrBackstopTrigger (also with
        # ``.natural``). A bare ``RelativeSlowdownDetector`` -- arm C's
        # gateless detector via ``wrap_natural_detector=lambda natural:
        # natural`` -- has no ``.natural`` attribute; return ``self``
        # so the snapshotters can still read ``.latest`` from the inner
        # detector via ``wrapper_obj.natural.latest`` (the fallback
        # path in ``should_grow`` already uses ``wrapper.latest``
        # when the wrapped object has no ``.natural``).
        value = getattr(self._wrapped, "natural", None)
        return value if value is not None else self._wrapped

    @property
    def last_trigger(self) -> str | None:
        # The outer production trigger exposes ``last_trigger`` to
        # distinguish natural-vs-backstop. A bare RelativeSlowdownDetector
        # has no such label (it has no backstop); return ``None``.
        return getattr(self._wrapped, "last_trigger", None)

    @property
    def gate_ready(self) -> bool | None:
        """Forward canonical gate readiness when the outer trigger has it."""
        value = getattr(self._wrapped, "gate_ready", None)
        return None if value is None else bool(value)

    def elapsed(self) -> float:
        # The outer trigger is the canonical source of wall-clock
        # elapsed time. A bare RelativeSlowdownDetector (arm C's
        # identity wrap) has no clock; return 0.0 in that case so the
        # ``seconds_since_segment_start`` telemetry field is a valid
        # number rather than a crash.
        elapsed_fn = getattr(self._wrapped, "elapsed", None)
        if elapsed_fn is None:
            return 0.0
        return float(elapsed_fn())

    # -- SaturationDetector contract --

    def should_grow(self, *, history: Sequence[float]) -> bool:
        # Timestamp the call before delegating so the first value truly
        # represents the wrapper's first call and later deltas include the
        # complete interval between detector invocations.
        call_time = float(self._clock())
        decision = self._wrapped.should_grow(history=history)
        # Read telemetry. `[StallGrowTrigger 2026-08-22]` A wrapper that
        # declares ``publishes_own_verdict = True`` owns the decision
        # sentence -- its OWN ``latest`` (``fired``/``reason``/ratios)
        # is the source of truth for the row. Reading through
        # ``natural.latest`` there would attribute the INNER detector's
        # retired verdict text to a decision it did not make. Wrappers
        # without the flag keep the historical seam exactly as before:
        # the production harness wraps the OUTER
        # ``NaturalOrBackstopTrigger`` (SPEC R1-2): the OUTER has
        # ``.natural`` (the inner ``RelativeSlowdownDetector``) and
        # ``.last_trigger`` -- but the OUTER itself has no ``.latest``.
        # The wrapper's seam is therefore ``wrapped.natural.latest()``.
        #
        # Unit tests can wrap the wrapper around a
        # ``RelativeSlowdownDetector`` directly (T3, T3b). The
        # detector exposes ``.latest`` itself -- so the fallback
        # below handles that case without breaking the SPEC seam.
        # If the wrapped object has neither attribute, the row
        # carries nulls: the wrapper does NOT silently guess.
        if getattr(self._wrapped, "publishes_own_verdict", False) and hasattr(
            self._wrapped, "latest"
        ):
            try:
                latest = _latest_telemetry(self._wrapped)
            except Exception as exc:  # noqa: BLE001 -- strict production must stop
                if self._strict_io:
                    raise RuntimeError(
                        "RoundLogger: strict telemetry extraction failed"
                    ) from exc
                latest = {}
        elif hasattr(self._wrapped, "natural"):
            try:
                inner = self._wrapped.natural  # type: ignore[attr-defined]
                latest = _latest_telemetry(inner)
            except Exception as exc:  # noqa: BLE001 -- strict production must stop
                if self._strict_io:
                    raise RuntimeError(
                        "RoundLogger: strict telemetry extraction failed"
                    ) from exc
                latest = {}
        elif hasattr(self._wrapped, "latest"):
            try:
                latest = _latest_telemetry(self._wrapped)
            except Exception as exc:  # noqa: BLE001 -- strict production must stop
                if self._strict_io:
                    raise RuntimeError(
                        "RoundLogger: strict telemetry extraction failed"
                    ) from exc
                latest = {}
        else:
            if self._strict_io:
                raise RuntimeError(
                    "RoundLogger: wrapped detector exposes no telemetry source"
                )
            latest = {}
        # The natural-vs-backstop split lives on the OUTER object.
        # The inner detector has no ``last_trigger``; ``None`` is the
        # correct value when the wrapper is around the inner.
        try:
            last_trigger = self.last_trigger
        except AttributeError:
            # A direct unit-test wrapper around RelativeSlowdownDetector has
            # no natural-vs-backstop trigger label; that is a valid null, not
            # a production telemetry failure. Production outer triggers do
            # expose the property and are still strict below.
            last_trigger = None
        except Exception as exc:  # noqa: BLE001 -- strict mode needs complete telemetry
            if self._strict_io:
                raise RuntimeError(
                    "RoundLogger: strict trigger telemetry extraction failed"
                ) from exc
            last_trigger = None
        # Build the row. The drop is ``history[-2] - history[-1]``;
        # ``null`` when history has fewer than 2 entries.
        if history is not None and len(history) >= 2:
            drop = float(history[-2]) - float(history[-1])
            drop_value: float | None = _safe_float(drop)
        else:
            drop_value = None
        val_loss = float(history[-1]) if history else None
        reason_text = latest.get("reason") if latest else None
        fired = bool(latest.get("fired")) if latest else False
        reason_code = _classify_reason_code(reason_text, fired)
        # Wall-clock measurement.
        now = call_time
        if self._wall_clock_zero is None:
            self._wall_clock_zero = now
        wall_clock_s = float(now - self._wall_clock_zero)
        if self._previous_wall_clock is None:
            round_seconds: float | None = None
        else:
            round_seconds = float(now - self._previous_wall_clock)
        self._previous_wall_clock = now
        # VRAM (null when CUDA is absent). Lazy import so CPU-only
        # workers do not pay the cost.
        #
        # ``max_memory_reserved`` returns the high-water mark SINCE
        # the last ``reset_peak_memory_stats``. Without a per-round
        # reset the value is cumulative from tournament start
        # (``tournament_recipe.py:514-515``) and rounds 1+ inherit
        # round 0's peak -- which would record an ever-growing
        # number instead of the per-round peak. Reset the stats
        # FIRST so the reading captures the previous round's peak
        # (the wrapper is called AFTER the round completed, so the
        # peak between this reset and the call is exactly the
        # round that just finished). The next round's allocations
        # then accumulate from a zero baseline again.
        peak_vram_reserved_bytes: int | None = None
        try:
            import torch  # noqa: PLC0415 -- lazy import keeps the wrapper import-light

            if torch.cuda.is_available():
                peak_vram_reserved_bytes = int(torch.cuda.max_memory_reserved())
                torch.cuda.reset_peak_memory_stats()
        except Exception:  # noqa: BLE001 -- defensive: CUDA absent / driver missing must not crash
            peak_vram_reserved_bytes = None
        row = {
            "round_index_global": int(self._round_index_global),
            "round_index_in_segment": int(self._round_index_in_segment),
            "segment_index": int(self._segment_index),
            "val_loss": _safe_float(val_loss),
            "drop": drop_value,
            "should_grow": bool(decision),
            "reason": reason_text,
            "reason_code": reason_code,
            "last_trigger": last_trigger,
            "reference_drop": (
                _json_safe(latest.get("reference_drop")) if latest else None
            ),
            "current_drop": (
                _json_safe(latest.get("current_drop")) if latest else None
            ),
            "ratio": _json_safe(latest.get("ratio")) if latest else None,
            "grad_cv": _json_safe(latest.get("grad_cv")) if latest else None,
            "grad_live_blocks": (
                _json_safe(latest.get("grad_live_blocks")) if latest else None
            ),
            "gate_ready": (
                _json_safe(latest.get("gate_ready")) if latest else None
            ),
            "gate_open_streak": (
                _json_safe(latest.get("gate_open_streak")) if latest else None
            ),
            "gate_confirmation_windows": (
                _json_safe(latest.get("gate_confirmation_windows"))
                if latest
                else None
            ),
            "gate_diagnostics": (
                _json_safe(latest.get("gate_diagnostics")) if latest else None
            ),
            "nonpositive_streak": (
                _json_safe(latest.get("nonpositive_streak")) if latest else None
            ),
            # `[StallGrowTrigger 2026-08-22]` Audit columns for the
            # admission wrapper's symmetric-K verdicts. Null on legacy
            # wrappers (absent key), so the schema only grows.
            "grow_streak": (
                _json_safe(latest.get("grow_streak")) if latest else None
            ),
            "hold_streak": (
                _json_safe(latest.get("hold_streak")) if latest else None
            ),
            "grad_rms": (
                _json_safe(latest.get("grad_rms")) if latest else None
            ),
            "grad_rms_floor_effective": (
                _json_safe(latest.get("grad_rms_floor_effective"))
                if latest
                else None
            ),
            "reference_confirmed": (
                _json_safe(latest.get("reference_confirmed"))
                if latest
                else None
            ),
            "windows_since_reference": (
                _json_safe(latest.get("windows_since_reference"))
                if latest
                else None
            ),
            "grace_fired": (
                _json_safe(latest.get("grace_fired")) if latest else None
            ),
            "wall_clock_s": _safe_float(wall_clock_s),
            "round_seconds": _safe_float(round_seconds),
            "peak_vram_reserved_bytes": (
                int(peak_vram_reserved_bytes)
                if peak_vram_reserved_bytes is not None
                else None
            ),
        }
        # `[SHADOW 2026-08-13]` Observation-only extras, AFTER the decision
        # and AFTER every decision-relevant field above is already built --
        # a shadow failure can therefore never corrupt the decision record.
        # Strict mode still stops the run (an unobservable declared shadow
        # channel is a broken observability contract, same rationale as
        # strict_io for the row itself); compatibility mode records the
        # failure text in-row rather than dropping the row.
        if self._shadow_metrics_fn is not None:
            try:
                row["shadow"] = _json_safe(dict(self._shadow_metrics_fn()))
            except Exception as exc:  # noqa: BLE001 -- see strict/compat split above
                if self._strict_io:
                    raise RuntimeError(
                        "RoundLogger: shadow metrics extraction failed"
                    ) from exc
                row["shadow"] = {"error": repr(exc)}
        # Count the call before persistence so the sidecar distinguishes an
        # attempted row from a row that was actually written. Increment the
        # row indices in ``finally``: compatibility-mode write failures must
        # leave an honest gap rather than reusing the failed row's index.
        self._round_rows_attempted += 1
        failures_before = self._write_failure_count
        try:
            self._write_row(row)
        finally:
            self._round_index_global += 1
            self._round_index_in_segment += 1
        if self._write_failure_count == failures_before:
            self._round_rows_written += 1
        return decision

    def note_growth_event(self, history_length: int) -> None:
        # Forward to the wrapped detector first so its internal
        # state is correct (the inner detector's reference resets
        # here; the outer's clock also resets).
        self._wrapped.note_growth_event(history_length)
        # Reset the within-segment round counter and increment the
        # segment index. The detection of a NEW segment is the
        # round at which the OUTER trigger fired ``should_grow``
        # returning True; the wrapper has just been told the event
        # was committed, so the NEXT round will be round 0 of the
        # new segment.
        self._round_index_in_segment = 0
        self._segment_index += 1

    def close(self) -> None:
        """Publish logger health and release any logger-owned state.

        Rows are opened and flushed individually, so there is no buffered
        data to lose here.  The small sidecar makes a swallowed filesystem
        failure visible to the end-of-run summary without changing the
        driver's event log.
        """
        if self._closed:
            return
        self._closed = True
        status = {
            "round_rows_attempted": int(self._round_rows_attempted),
            "round_rows_written": int(self._round_rows_written),
            "write_failure_count": int(self._write_failure_count),
            "last_write_failure": self._last_write_failure,
        }
        status_path = self._run_dir / "round_log_status.json"
        try:
            status_path.parent.mkdir(parents=True, exist_ok=True)
            payload = (
                json.dumps(_json_safe(status), sort_keys=True, allow_nan=False)
                + "\n"
            ).encode("utf-8")
            tmp = status_path.with_suffix(status_path.suffix + ".tmp")
            with tmp.open("wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(tmp), str(status_path))
            self._fsync_directory(status_path.parent)
        except Exception as exc:  # noqa: BLE001 -- reporting must not stop training
            self._record_write_failure(exc)
            if self._strict_io:
                raise RuntimeError(
                    f"RoundLogger: cannot persist status {status_path}"
                ) from exc

    def _record_write_failure(self, exc: BaseException) -> None:
        self._write_failure_count += 1
        self._last_write_failure = repr(exc)

    def _hydrate_from_existing_log(self) -> None:
        """Continue counters/timing when a run is resumed in-place."""
        if not self._path.exists():
            return
        # Every durable row written by this class ends in ``\n``. A process
        # killed during the final write can leave a partial tail; discard only
        # that tail before parsing so a strict production resume can recover
        # the valid prefix. A complete line with a newline remains strict and
        # fails loudly if its JSON/counters are malformed.
        try:
            raw = self._path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                last_newline = raw.rfind(b"\n")
                with self._path.open("r+b") as fh:
                    fh.truncate(last_newline + 1)
                    fh.flush()
                    os.fsync(fh.fileno())
        except Exception as exc:  # noqa: BLE001 -- strict resume must stop
            self._record_write_failure(exc)
            if self._strict_io:
                raise RuntimeError(
                    f"RoundLogger: cannot repair partial existing log: {self._path}"
                ) from exc
            return
        last: dict[str, Any] | None = None
        try:
            with self._path.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    if not raw_line.strip():
                        continue
                    parsed = json.loads(raw_line)
                    if not isinstance(parsed, dict):
                        raise ValueError("round log row is not an object")
                    last = parsed
        except Exception as exc:  # noqa: BLE001 -- strict resume must stop
            self._record_write_failure(exc)
            if self._strict_io:
                raise RuntimeError(
                    f"RoundLogger: existing log cannot be resumed: {self._path}"
                ) from exc
            return
        if last is None:
            return
        try:
            self._round_index_global = int(last["round_index_global"]) + 1
            self._round_index_in_segment = int(
                last.get("round_index_in_segment", last["round_index_global"])
            ) + 1
            # Older round logs predate explicit segment columns. They are
            # still recoverable: the first segment is zero and the global
            # index is the best available within-segment cursor.
            self._segment_index = int(last.get("segment_index", 0))
            self._round_rows_attempted = self._round_index_global
            self._round_rows_written = self._round_index_global
            last_wall_clock = _safe_float(last.get("wall_clock_s"))
        except (KeyError, TypeError, ValueError) as exc:
            self._record_write_failure(exc)
            if self._strict_io:
                raise RuntimeError(
                    f"RoundLogger: existing log has invalid counters: {self._path}"
                ) from exc
            return
        # ``perf_counter`` is process-local. Preserve the prior cumulative
        # value as an offset, but let the resumed process establish the next
        # round delta from its own first detector call.
        if last_wall_clock is not None:
            self._wall_clock_zero = float(self._clock()) - last_wall_clock
            self._previous_wall_clock = None

    @staticmethod
    def _reset_peak_memory_stats() -> None:
        """Start a fresh CUDA high-water window without affecting a run."""
        try:
            import torch  # noqa: PLC0415 -- keep CPU imports light

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:  # noqa: BLE001 -- missing CUDA must yield null readings
            return

    # -- write mechanics --

    def _write_row(self, row: dict) -> None:
        """Serialise one row. Closes-and-reopens on a stale handle so
        the wrapper survives a process that runs for hours.

        Per SPEC 3.3:
          - Pre-coerce floats FIRST (the ``_json_safe`` pass below),
            THEN dump with ``allow_nan=False`` so a missed case is
            a loud failure rather than a ``NaN`` token.
          - A row is never dropped: if serialisation still fails,
            write a row carrying ``_serialisation_error`` so the
            gap is visible in the file itself.
          - In compatibility mode a write failure is caught, counted,
            and reported at the end.  In production strict mode it
            propagates after the failure has been counted, so a run
            cannot claim a decision it failed to record.
        """
        safe_row = _json_safe(row)
        try:
            line = json.dumps(safe_row, sort_keys=True, allow_nan=False) + "\n"
        except (TypeError, ValueError) as exc:
            # The pre-coercion should have caught everything, but a
            # custom object sneaking through (e.g. a numpy scalar
            # from a future caller) must not silently drop the row.
            if self._strict_io:
                self._record_write_failure(exc)
                raise RuntimeError(
                    "RoundLogger: row serialization failed in strict mode"
                ) from exc
            fallback = {
                "round_index_global": int(row.get("round_index_global", -1)),
                "_serialisation_error": repr(exc),
            }
            try:
                line = json.dumps(fallback, sort_keys=True, allow_nan=False) + "\n"
            except Exception as inner_exc:  # noqa: BLE001 -- last-resort: record the failure
                self._record_write_failure(inner_exc)
                # Keep a visible gap marker even if a patched/custom JSON
                # encoder fails a second time. This literal contains only an
                # integer and fixed ASCII, so it does not depend on JSON
                # serialisation being healthy.
                try:
                    row_index = int(row.get("round_index_global", -1))
                except (TypeError, ValueError):
                    row_index = -1
                line = (
                    '{"_serialisation_error":true,'
                    f'"round_index_global":{row_index}}}\n'
                )
        try:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception as exc:  # noqa: BLE001 -- filesystem failure must not crash the run
            self._record_write_failure(exc)
            if self._strict_io:
                raise RuntimeError(
                    f"RoundLogger: durable row write failed for {self._path}"
                ) from exc

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        """Durably publish an atomic sidecar replace on POSIX."""
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        fd = os.open(str(path), flags)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


__all__ = ["RoundLogger", "_classify_reason_code", "_safe_float", "_json_safe"]
