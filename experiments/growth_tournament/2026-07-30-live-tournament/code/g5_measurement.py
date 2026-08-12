"""G5 measurement harness -- the short measurement run.

This is the deliverable B of the G5 SPEC. It runs the EXISTING
``KosuADriver`` at a reduced budget and produces five numbers that
answer PREFLIGHT_PLAN §G5's questions:

    1. real tokens/sec of the base phase and each growth segment;
    2. whether the natural trigger ever fires, which loss/gate refusal
       reason applied, and whether gate admission stayed closed;
    3. round-to-round loss drop and wobble of the growth phase
       (with enough detail to set ratio threshold and smoothing);
    4. wall-clock of one tournament event and whether the
       successive-halving ladder was truncated by its 30-min budget;
    5. whether ``micro_batch=128`` survives growth (peak VRAM per
       round as depth increases).

This module changes the engine in **zero** places. It depends only
on seams the engine already exposes (``SaturationDetector``,
``resolve_base_tokens_per_step``, ``TournamentRecorder`` output).
The only knobs it adjusts are:

    * ``growth_events=2``  (vs 7 in production)
    * ``total_ceiling_seconds=4*3600.0``  (vs 24*3600.0)

Every other value -- ``base_micro_batch``, ``train_steps_per_round``,
``growth_interval_seconds``, ``tournament_rung_plan``,
``tournament_budget_seconds``, thresholds, LR, optimizer, scheduler
-- stays at its production value. Minimum divergence is the point:
a number measured under a different configuration answers a
different question, which is the exact error this whole gate
exists to avoid.

The script emits ``<run_dir>/g5_summary.json`` containing the
five measurements. It never emits ``PASS``/``FAIL``/``ADOPT``/
``NOT_ADOPTED`` or a recommendation; that is a SPEC violation.
If a question cannot be answered (e.g. the run stopped before a
second event), the field is the string ``"unmeasured"`` with a
sibling ``"_why"`` field giving the mechanical cause.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Path bootstrap. Mirrors ``run_kosu_a.py`` so the harness can be
# invoked either as a module from ``code/`` or as a script with
# the directory already on sys.path.
# ---------------------------------------------------------------------------
_THIS = Path(__file__).resolve().parent
_REPO = _THIS.parents[3]
for _p in (str(_REPO), str(_THIS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_kosu_a import (  # noqa: E402
    RUN_A_SPEC,
    KosuADriver,
    _read_event_log,
    resolve_base_tokens_per_step,
)

from round_logger import RoundLogger, _json_safe  # noqa: E402


# ---------------------------------------------------------------------------
# G5 spec: production spec with EXACTLY two fields changed.
# ---------------------------------------------------------------------------
def build_g5_spec(base_spec: Any = RUN_A_SPEC) -> Any:
    """Build the G5 spec by ``dataclasses.replace`` on the production
    spec, changing **exactly** two fields and nothing else.

    The two fields are ``growth_events`` and
    ``total_ceiling_seconds``. Every other value -- ``micro_batch``,
    ``train_steps_per_round``, ``growth_interval_seconds``,
    ``tournament_rung_plan``, ``tournament_budget_seconds``,
    thresholds, LR, optimizer, scheduler -- stays at the
    production value. T7 of the test plan asserts this
    discipline by diffing the two dataclasses field by field.
    """
    return dataclasses.replace(
        base_spec,
        growth_events=2,
        total_ceiling_seconds=4 * 3600.0,
    )


# ---------------------------------------------------------------------------
# Path helpers.
# ---------------------------------------------------------------------------
def _round_log_path(run_dir: Path) -> Path:
    return run_dir / "round_log.jsonl"


def _event_log_path(run_dir: Path) -> Path:
    return run_dir / "event_log.jsonl"


def _tournament_event_paths(run_dir: Path) -> list[Path]:
    """All per-event TournamentRecorder JSONL files, in event order.

    The recorder writes one file per event
    ``<results_dir>/tournament_event_NNNN.jsonl`` (zero-padded to
    4, per SPEC R1-4). The result directory is the canonical
    ``<run_dir>/results/`` per the production driver.
    """
    results_dir = run_dir / "results"
    if not results_dir.exists():
        return []
    files = sorted(results_dir.glob("tournament_event_*.jsonl"))
    return list(files)


def _detect_reusable_run_state(run_dir: Path, spec: Any) -> list[str]:
    """Return every pre-existing entry in a G5 run directory.

    An empty list means the directory is clean. The driver resumes from
    more than one artifact (including the base checkpoint and recorder
    output), so checking only ``event_log.jsonl`` is insufficient. G5
    therefore accepts an existing directory only when it has no entries;
    unknown entries are treated as unsafe rather than silently reused.

    The G5 measurement harness calls this and refuses the run
    when the list is non-empty, because the production driver's
    resume path advances the controller counters without touching
    the wrapper and the detector's reference window inside the
    resumed segment would be wrong.
    """
    del spec  # retained in the helper signature for callers/tests
    if not run_dir.exists():
        return []
    return sorted(entry.name for entry in run_dir.iterdir())


# ---------------------------------------------------------------------------
# Source: run the actual KosuADriver with the RoundLogger wrapping
# the outer trigger.
# ---------------------------------------------------------------------------
def run_g5(
    run_dir: Path,
    *,
    spec: Any = None,
    device: str = "cuda",
) -> dict:
    """Drive the G5 measurement run; return the summary dict.

    The scale-resolved driver constructs the outer
    ``GateAwareNaturalTrigger`` inside ``_build_growth_session`` and exposes
    it as ``self._trigger``. The isolated CPU seam may expose the historical
    ``NaturalOrBackstopTrigger``. The harness interposes at that existing
    lifecycle seam after the session is built and before the controller loop
    starts; the wrapper is then installed both as the controller detector and
    as the driver's trigger reference. The existing ``driver.run()`` owns the
    complete base/growth loop.

    Args:
      run_dir: Run directory.
      spec: G5 spec (defaults to ``build_g5_spec()``).
      device: ``"cpu"`` for the test path; ``"cuda"`` for the
        production run.
      The run directory must be empty (or not yet exist). Reusing any
        prior artifact would mix the driver's resume state with fresh
        round counters and is rejected.
    """
    if spec is None:
        spec = build_g5_spec()
    run_dir = Path(run_dir)
    # The harness needs a CLEAN run directory. A reused run directory
    # is a measurement provenance defect:
    #   * the driver resumes from prior ``event_log.jsonl`` entries
    #     (run_kosu_a.py:2217-2273) and may skip the base phase when a
    #     closing checkpoint exists;
    #   * ``_replay_architecture`` advances controller counters without
    #     touching the wrapper (run_kosu_a.py:2669-2745);
    #   * stale recorder files can be mixed into the new summary.
    # Refuse the run rather than silently produce a corrupted measurement.
    run_dir.mkdir(parents=True, exist_ok=True)
    conflicting = _detect_reusable_run_state(run_dir, spec)
    if conflicting:
        raise RuntimeError(
            "G5 harness: run directory already contains existing entries: "
            f"{conflicting}. G5 measurement requires an empty run directory "
            "because the production driver resumes from prior state and the "
            "round/detector counters would otherwise diverge. Use a fresh "
            "run_dir; the harness never reuses measurement artifacts."
        )
    driver = KosuADriver(run_dir=run_dir, spec=spec, device=device)
    # Wrap the OUTER trigger AFTER the driver has built the
    # growth session. The driver exposes it as ``self._trigger``
    # (set in ``_build_growth_session`` at run_kosu_a.py:1523).
    # The controller reads its detector on every round.  The wrapper holds
    # the original trigger so all decisions and growth-event notifications
    # still forward to the production object.
    _install_round_logger(driver, run_dir=run_dir)
    driver_status: dict[str, Any] | None = None
    try:
        driver_status = driver.run()
    finally:
        wrapper = getattr(driver, "_g5_round_logger", None)
        if isinstance(wrapper, RoundLogger):
            wrapper.close()
    summary = compute_g5_summary(
        run_dir,
        spec=spec,
        round_logger=(
            wrapper if isinstance(wrapper, RoundLogger) else None
        ),
        driver_status=driver_status,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    # Sanitise ONCE and return the SAME object that is written. The
    # persisted file and the returned value must be equal by construction
    # (DEFECT 1): they share the same JSON-representable structure, and
    # ``main()`` is therefore free to report the path without any second
    # write (DEFECT 2).
    sanitized = _json_safe(summary)
    out_path = run_dir / "g5_summary.json"
    out_path.write_text(
        json.dumps(sanitized, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return sanitized


def _install_round_logger(driver: KosuADriver, *, run_dir: Path) -> None:
    """Wrap the driver's outer trigger with a RoundLogger.

    The driver builds ``self._trigger`` inside
    ``_build_growth_session``; the controller holds a reference
    under ``self._session.growth_controller._detector``. We
    replace the controller's detector with the wrapper; the
    wrapper holds a reference to the original trigger so the
    ``note_growth_event`` call chain still works.

    The driver's ``run()`` does this sequence:
      1. ``self._session = self._build_growth_session(...)``
      2. optionally ``self._replay_architecture(n_done)``
      3. ``self._session.growth_controller.run(stop_flag=...)``

    The harness wraps that bound lifecycle method on this driver instance;
    after the original returns it installs the RoundLogger before step 3.
    """
    original = driver._build_growth_session

    def _build_and_wrap(*args, **kwargs):
        session = original(*args, **kwargs)
        # The driver assigns ``self._trigger`` inside the
        # ORIGINAL ``_build_growth_session``. Reach for it.
        trigger = getattr(driver, "_trigger", None)
        if trigger is None:
            raise RuntimeError(
                "G5 harness: driver's _trigger is missing after "
                "_build_growth_session; the seam has changed."
            )
        controller = session.growth_controller
        if isinstance(trigger, RoundLogger):
            if not trigger.strict_io:
                # Compatibility logger already satisfies the harness mode.
                # The driver may have exposed the same logger as ``_trigger``
                # while the controller still retained the inner detector;
                # make the seam explicit in both cases.
                controller._detector = trigger
                driver._round_logger = trigger  # type: ignore[attr-defined]
                driver._g5_round_logger = trigger  # type: ignore[attr-defined]
                return session
            # Production wiring is intentionally strict. G5 is a standalone
            # measurement harness, so unwrap it and install a non-strict
            # compatibility logger while preserving the same trigger object.
            trigger = trigger.wrapped
        wrapper = RoundLogger(
            trigger, run_dir=run_dir,
            log_filename="round_log.jsonl",
        )
        # Replace the controller's detector. The controller reads
        # ``self._detector`` on every round. The wrapper is a
        # ``SaturationDetector`` by inheritance, so the controller
        # sees no type change.
        controller._detector = wrapper
        # The driver itself calls ``note_growth_event`` on its trigger
        # after a committed event and reads ``natural``/``last_trigger``
        # while recording the event. Point it at the same wrapper so
        # the segment counters, detector state, and event-log tag all
        # advance through one object.
        driver._trigger = wrapper  # type: ignore[attr-defined]
        driver._round_logger = wrapper  # type: ignore[attr-defined]
        # Stash the wrapper on the driver so callers can inspect it.
        driver._g5_round_logger = wrapper  # type: ignore[attr-defined]
        return session

    driver._build_growth_session = _build_and_wrap  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Summary computation.
# ---------------------------------------------------------------------------
def _read_round_log(run_dir: Path) -> list[dict]:
    """Read the round log; return the parsed records in order.

    A trailing partial line is dropped (defensive: a crash mid-write
    would leave one half-written line). Returns an empty list when
    the file does not exist.
    """
    path = _round_log_path(run_dir)
    if not path.exists():
        return []
    records: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _read_tournament_event(path: Path) -> dict:
    """Read the SUMMARY line of a per-event tournament JSONL file.

    The recorder writes one row per candidate then a final
    ``summary`` row. The fields we need are on the summary row.
    """
    summary: dict | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("row_kind") == "summary":
            summary = row
    return summary or {}


def _per_segment_stats(
    rows: list[dict],
    *,
    tokens_per_round: int,
    spec: Any,
) -> dict:
    """Compute per-segment stats from round rows.

    The first round of each segment (the
    ``boundary_round``) is EXCLUDED from the per-segment
    rate and reported separately as ``boundary_round_seconds``.
    That round's wall-clock contains the growth event -- candidate
    generation, the whole tournament ladder, docking, and the
    rollback gate -- so folding it in understates throughput by
    an amount that varies with tournament cost.
    """
    by_segment: dict[int, list[dict]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        seg = int(row.get("segment_index", 0))
        by_segment.setdefault(seg, []).append(row)
    out_segments: dict[str, dict] = {}
    for seg, seg_rows in sorted(by_segment.items()):
        seg_rows.sort(key=lambda r: int(r.get("round_index_global", 0)))
        # Boundary round: the FIRST row of this segment is the
        # row that observed the boundary. We exclude it from the
        # RATE and report its ``round_seconds`` separately.
        # The boundary round's ``val_loss`` is INCLUDED in the
        # ratio trajectory (the trajectory is a property of the
        # segment's loss curve, not of throughput).
        boundary_round = seg_rows[0]
        boundary_seconds = boundary_round.get("round_seconds")
        non_boundary = seg_rows[1:]
        n = len(non_boundary)
        boundary_measurement: float | str
        boundary_why: str | None = None
        if isinstance(boundary_seconds, (int, float)) and math.isfinite(
            float(boundary_seconds)
        ):
            boundary_measurement = float(boundary_seconds)
        else:
            boundary_measurement = "unmeasured"
            boundary_why = (
                "the first round of the segment has no finite round_seconds"
            )

        # Compute the rate only from non-boundary rounds.  A missing or
        # non-positive interval makes the rate unmeasurable; treating it as
        # zero would fabricate throughput.
        timed_seconds = [
            float(r["round_seconds"])
            for r in non_boundary
            if isinstance(r.get("round_seconds"), (int, float))
            and math.isfinite(float(r["round_seconds"]))
            and float(r["round_seconds"]) > 0.0
        ]
        if n > 0 and len(timed_seconds) == n:
            total_seconds: float | str = float(sum(timed_seconds))
            mean_seconds: float | str = float(total_seconds / n)
            tokens_per_second: float | str = float(
                tokens_per_round / float(mean_seconds)
            )
            timing_why = None
        else:
            total_seconds = "unmeasured"
            mean_seconds = "unmeasured"
            tokens_per_second = "unmeasured"
            timing_why = (
                "one or more non-boundary rounds lacks a finite positive "
                "round_seconds value"
            )

        # Drop statistics cover every round in the segment.  Only the
        # throughput calculation excludes the boundary round; its loss
        # drop is still part of the observed loss curve.
        drops = [
            float(r["drop"])
            for r in seg_rows
            if r.get("drop") is not None and isinstance(r["drop"], (int, float))
            and math.isfinite(float(r["drop"]))
        ]
        if drops:
            mean_drop = statistics.fmean(drops)
            median_drop = statistics.median(drops)
            stdev_drop = statistics.stdev(drops) if len(drops) >= 2 else 0.0
            frac_negative = sum(1 for d in drops if d < 0) / len(drops)
            drops_why = None
        else:
            mean_drop = "unmeasured"
            median_drop = "unmeasured"
            stdev_drop = "unmeasured"
            frac_negative = "unmeasured"
            drops_why = "the segment has no finite drop values"
        # Ratio trajectory recomputed offline for ``smoothing in
        # {1,2,3}`` from the logged ``val_loss`` series. The
        # boundary round's ``val_loss`` is included here: the
        # trajectory is a property of the segment's loss curve,
        # not throughput.
        val_losses = [
            float(r["val_loss"])
            for r in seg_rows
            if r.get("val_loss") is not None
        ]
        ratio_trajectories = {
            str(smoothing): _ratio_trajectory(val_losses, smoothing=smoothing)
            for smoothing in (1, 2, 3)
        }
        segment_output: dict[str, Any] = {
            "round_count": int(n),
            "boundary_round_seconds": boundary_measurement,
            "mean_round_seconds": mean_seconds,
            "total_seconds": total_seconds,
            "tokens_per_second": tokens_per_second,
            "drop_count": len(drops),
            "drop_mean": mean_drop,
            "drop_median": median_drop,
            "drop_stdev": stdev_drop,
            "drop_fraction_negative": frac_negative,
            "count": len(drops),
            "mean": mean_drop,
            "median": median_drop,
            "stdev": stdev_drop,
            "fraction_negative": frac_negative,
            # Keep the smoothing=2 list as a convenient stable view and
            # expose all three required offline trajectories beside it.
            "ratio_trajectory_recomputed": ratio_trajectories["2"],
            "ratio_trajectories": ratio_trajectories,
        }
        if boundary_why is not None:
            segment_output["_why_boundary_round_seconds"] = boundary_why
        if timing_why is not None:
            segment_output["_why_total_seconds"] = timing_why
            segment_output["_why_mean_round_seconds"] = timing_why
            segment_output["_why_tokens_per_second"] = timing_why
        if drops_why is not None:
            segment_output["_why_drop_mean"] = drops_why
            segment_output["_why_drop_median"] = drops_why
            segment_output["_why_drop_stdev"] = drops_why
            segment_output["_why_drop_fraction_negative"] = drops_why
            segment_output["_why_mean"] = drops_why
            segment_output["_why_median"] = drops_why
            segment_output["_why_stdev"] = drops_why
            segment_output["_why_fraction_negative"] = drops_why
        out_segments[str(seg)] = segment_output
    return out_segments


def _ratio_trajectory(val_losses: list[float], *, smoothing: int) -> list[float | None]:
    """Recompute the ``RelativeSlowdownDetector`` ratio trajectory
    offline from the logged ``val_loss`` series.

    The detector's own formula (`[BUGFIX 2026-08-12]`, mirrors
    ``relative_slowdown_detector.RelativeSlowdownDetector.should_grow``):
    ``mean(last smoothing drops) / peak-so-far(mean(last smoothing
    drops))``, evaluated at every step. This is the SEQUENCE of ratios,
    one per ``val_loss`` entry from the point at which ``2*smoothing``
    drops exist. The reference is peak-TRACKED across the sequence, not
    a frozen average of the first ``smoothing`` drops -- see the live
    detector's ``should_grow`` docstring for why a frozen opening
    reference deadlocks on a delayed-onset (e.g. zero-init gateless
    growth) segment. This offline recomputation must stay bit-for-bit
    consistent with the live detector's formula (enforced by
    ``test_t9_offline_ratio_recomputation_reproduces_detector_at_smoothing_2``).
    """
    if smoothing < 1:
        return []
    drops = [
        val_losses[i - 1] - val_losses[i]
        for i in range(1, len(val_losses))
    ]
    out: list[float | None] = []
    peak: float | None = None
    for i in range(len(drops)):
        available = drops[: i + 1]
        if len(available) < 2 * smoothing:
            out.append(None)
            continue
        recent = available[-smoothing:]
        current = sum(recent) / len(recent)
        # Must match the live detector's seeding exactly (see
        # ``RelativeSlowdownDetector.should_grow``): on the FIRST
        # evaluation, seed the peak from ``max(opening window, current
        # window)`` -- not from ``current`` alone -- since a
        # fast-decaying series' opening rate is the true peak even
        # though it is never revisited as ``current`` again. Every
        # later iteration only ever compares against the running max.
        if peak is None:
            opening = available[:smoothing]
            opening_mean = sum(opening) / len(opening)
            if math.isfinite(current):
                peak = max(opening_mean, current) if math.isfinite(opening_mean) else current
            elif math.isfinite(opening_mean):
                peak = opening_mean
        elif math.isfinite(current):
            peak = max(peak, current)
        reference = peak
        if reference is None or reference <= 0.0:
            out.append(None)
        else:
            out.append(current / reference)
    return out


def _read_jsonl(path: Path) -> list[dict]:
    """Read valid object rows from a JSONL file.

    A partially written final line is ignored.  The driver and recorder
    flush their rows independently, so a measurement summary must remain
    useful after an interrupted run.
    """
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _finite_positive(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    result = float(value)
    return result if math.isfinite(result) and result > 0.0 else None


def _base_tokens_per_second(run_dir: Path, *, spec: Any) -> tuple[float | str, str | None]:
    """Read base-phase throughput from the driver's existing telemetry.

    ``scripts/train_base.py`` records ``consumed_tokens`` and
    ``elapsed_sec`` on its closing ``done`` row.  Those are preferred over
    the periodic display rate because they measure the completed base
    segment.  The periodic ``step`` rows are a fallback for an interrupted
    base phase.
    """
    path = run_dir / "telemetry.jsonl"
    rows = _read_jsonl(path)
    tokens_per_step = float(resolve_base_tokens_per_step(spec))
    done_rows = [row for row in rows if row.get("event") == "done"]
    for row in reversed(done_rows):
        tokens = _finite_positive(row.get("consumed_tokens"))
        elapsed = _finite_positive(row.get("elapsed_sec"))
        if tokens is not None and elapsed is not None:
            return tokens / elapsed, None

    rates = [
        float(row["steps_per_sec"]) * tokens_per_step
        for row in rows
        if row.get("event") == "step"
        and _finite_positive(row.get("steps_per_sec")) is not None
    ]
    if rates:
        return float(statistics.fmean(rates)), None
    return "unmeasured", f"no completed base throughput row in {path.name}"


def _natural_trigger_stats(
    rows: list[dict],
    *,
    records: list[dict],
    event_log_present: bool,
) -> dict:
    """Compute the natural-trigger histogram and the
    natural-vs-backstop split.

    Per SPEC R1-8: the histogram is keyed on ``reason_code``
    (the stable enum), NOT on the verbatim ``reason`` text
    (which embeds floats). Per SPEC R1-3: the split comes
    from the ``last_trigger`` column, cross-checked against
    the event log's ``trigger`` field; if the two disagree,
    the field is marked ``"inconsistent"``.
    """
    rounds = [r for r in rows if isinstance(r, dict)]
    # Histogram (keys are reason codes).
    histogram: Counter[str] = Counter({
        "insufficient_drops": 0,
        "reference_not_positive": 0,
        "nonfinite_loss_signal": 0,
        "still_improving": 0,
        "grad_imbalance": 0,
        "nonpositive_loss_drop": 0,
        "gate_closed": 0,
        "gate_inspection_error": 0,
        "fired": 0,
        "unclassified": 0,
    })
    for r in rounds:
        code = str(r.get("reason_code", "unclassified"))
        histogram[code] += 1
    growth_rows = [r for r in rounds if r.get("should_grow") is True]
    row_triggers = [r.get("last_trigger") for r in growth_rows]
    all_row_triggers = [r.get("last_trigger") for r in rounds]
    n_natural = sum(1 for trigger in all_row_triggers if trigger == "natural")
    n_backstop = sum(1 for trigger in all_row_triggers if trigger == "backstop")
    n_unset = len(all_row_triggers) - n_natural - n_backstop
    # Cross-check against the event log's ``trigger`` field.
    # The event log records one ``trigger`` per EVENT (not per
    # round). Disagreement is marked.
    event_triggers = [
        rec.get("trigger")
        for rec in records
        if isinstance(rec, dict) and "trigger" in rec
    ]
    event_n_natural = sum(1 for trigger in event_triggers if trigger == "natural")
    event_n_backstop = sum(1 for trigger in event_triggers if trigger == "backstop")
    if not event_log_present:
        cross_check = "unmeasured"
    else:
        cross_check = (
            "consistent" if row_triggers == event_triggers else "inconsistent"
        )
    result = {
        "fired": bool(
            histogram.get("fired", 0) > 0 or n_natural > 0
        ),
        "n_natural": int(n_natural),
        "n_backstop": int(n_backstop),
        "n_unset": int(n_unset),
        "code_histogram": dict(histogram),
        "event_n_natural": int(event_n_natural),
        "event_n_backstop": int(event_n_backstop),
        "event_triggers": list(event_triggers),
        "cross_check": cross_check,
    }
    if cross_check == "unmeasured":
        result["_why_cross_check"] = "event_log.jsonl is absent"
    return result


def _vram_stats(rows: list[dict]) -> dict:
    """Per-segment peak VRAM (reserved) and the max over the whole run."""
    by_segment: dict[int, list[int]] = {}
    overall: list[int] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        v = r.get("peak_vram_reserved_bytes")
        if isinstance(v, (int, float)) and v is not None:
            vi = int(v)
            seg = int(r.get("segment_index", 0))
            by_segment.setdefault(seg, []).append(vi)
            overall.append(vi)
    per_segment: dict[str, int | str] = {}
    for seg, vals in sorted(by_segment.items()):
        per_segment[str(seg)] = int(max(vals)) if vals else "unmeasured"
    if not overall:
        why = "round log contains no CUDA reserved-memory readings"
        return {
            "per_segment_peak_bytes": "unmeasured",
            "overall_peak_bytes": "unmeasured",
            "_why_per_segment_peak_bytes": why,
            "_why_overall_peak_bytes": why,
            "_why": why,
        }
    return {
        "per_segment_peak_bytes": per_segment,
        "overall_peak_bytes": int(max(overall)),
    }


def _tournament_stats(run_dir: Path) -> Any:
    """Per-event tournament telemetry, sourced from the
    ``TournamentRecorder`` JSONL files.
    """
    files = _tournament_event_paths(run_dir)
    if not files:
        why = "no tournament_event_NNNN.jsonl files were found"
        return {
            "events": "unmeasured",
            "_why_events": why,
            "_why": why,
        }
    events: list[dict] = []
    for path in files:
        summary = _read_tournament_event(path)
        planned = summary.get("rungs_planned") if summary else None
        actual = summary.get("rungs_actually_run") if summary else None
        degraded = summary.get("degraded") if summary else None
        budget_expired = summary.get("budget_expired") if summary else None
        wall_clock = summary.get("wall_clock_seconds") if summary else None
        peak_vram = summary.get("peak_vram_bytes") if summary else None
        event: dict[str, Any] = {"file": str(path.name)}
        if (
            isinstance(wall_clock, (int, float))
            and not isinstance(wall_clock, bool)
            and math.isfinite(float(wall_clock))
        ):
            event["wall_clock_seconds"] = wall_clock
        else:
            event["wall_clock_seconds"] = "unmeasured"
            event["_why_wall_clock_seconds"] = (
                "the recorder summary has no finite wall_clock_seconds"
            )
        if isinstance(degraded, bool):
            event["degraded"] = degraded
        else:
            event["degraded"] = "unmeasured"
            event["_why_degraded"] = (
                "the recorder summary has no boolean degraded flag"
            )
        if isinstance(planned, list):
            event["rungs_planned"] = planned
        else:
            event["rungs_planned"] = "unmeasured"
            event["_why_rungs_planned"] = (
                "the recorder summary has no rungs_planned list"
            )
        if isinstance(actual, list):
            event["rungs_actually_run"] = actual
        else:
            event["rungs_actually_run"] = "unmeasured"
            event["_why_rungs_actually_run"] = (
                "the recorder summary has no rungs_actually_run list"
            )
        # ``degraded`` is not a deadline signal: candidate-generation
        # errors and post-ladder finalisation can set it too. The recipe
        # records the boolean ``budget_expired`` at the exact deadline
        # check; if an older/partial recorder file lacks that field, the
        # answer is unmeasured rather than inferred from elapsed time or
        # incomplete rung lists.
        truncated: bool | str
        truncated_why: str | None
        if isinstance(budget_expired, bool):
            truncated = budget_expired
            truncated_why = None
        else:
            truncated = "unmeasured"
            truncated_why = (
                "the recorder summary lacks the explicit budget_expired "
                "deadline signal"
            )
        event["budget_truncated"] = truncated
        if truncated_why is not None:
            event["_why_budget_truncated"] = truncated_why
        if (
            isinstance(peak_vram, (int, float))
            and not isinstance(peak_vram, bool)
            and math.isfinite(float(peak_vram))
        ):
            event["peak_vram_bytes"] = peak_vram
        else:
            event["peak_vram_bytes"] = "unmeasured"
            event["_why_peak_vram_bytes"] = (
                "the recorder summary has no finite peak_vram_bytes"
            )
        events.append(event)
    if not events:
        why = (
            "tournament files were present but none contained a valid "
            "summary row"
        )
        return {
            "events": "unmeasured",
            "_why_events": why,
            "_why": why,
        }
    return {"events": events}


def _round_log_failure_report(
    run_dir: Path,
    *,
    round_logger: RoundLogger | None,
) -> dict[str, Any]:
    if round_logger is not None:
        return {
            "count": int(round_logger.write_failure_count),
            "last": round_logger.last_write_failure,
        }
    status_rows = _read_jsonl(run_dir / "round_log_status.json")
    if status_rows:
        status = status_rows[-1]
        return {
            "count": int(status.get("write_failure_count", 0)),
            "last": status.get("last_write_failure"),
        }
    return {"count": 0, "last": None}


def compute_g5_summary(
    run_dir: Path,
    *,
    spec: Any,
    round_logger: RoundLogger | None = None,
    driver_status: dict[str, Any] | None = None,
) -> dict:
    """Compute the G5 summary from ``round_log.jsonl``,
    ``event_log.jsonl``, and the TournamentRecorder output.

    Returns a dict suitable for JSON serialisation. Fields are
    numbers or the string ``"unmeasured"`` with a sibling
    ``"_why"`` field; the script never emits a verdict.
    """
    summary: dict[str, Any] = {}
    run_dir = Path(run_dir)
    rows = _read_round_log(run_dir)
    records = _read_event_log(run_dir, spec)
    # Tokens per round is the helper's number; no recomputation.
    tokens_per_round = (
        int(spec.train_steps_per_round)
        * int(resolve_base_tokens_per_step(spec))
    )
    summary["tokens_per_round"] = int(tokens_per_round)
    base_tps, base_why = _base_tokens_per_second(run_dir, spec=spec)
    # ---- Per-segment stats ----
    if not rows:
        no_rows_why = "no round rows were recorded"
        if base_tps == "unmeasured":
            summary["tokens_per_second"] = "unmeasured"
            summary["_why_tokens_per_second"] = (
                f"base and growth throughput are unmeasured: {base_why}"
            )
        else:
            # Per SPEC §4.2 every ``unmeasured`` field carries a
            # sibling ``_why`` explaining the mechanical cause.
            # Without this, ``per_segment`` and ``boundary_round_seconds``
            # are bare strings whose reason a reader has to guess.
            summary["tokens_per_second"] = {
                "base": base_tps,
                "overall": "unmeasured",
                "per_segment": "unmeasured",
                "boundary_round_seconds": "unmeasured",
                "_why_overall": no_rows_why,
                "_why_per_segment": no_rows_why,
                "_why_boundary_round_seconds": no_rows_why,
            }
        summary["round_drops"] = "unmeasured"
        summary["_why_round_drops"] = no_rows_why
        summary["natural_trigger"] = "unmeasured"
        summary["_why_natural_trigger"] = no_rows_why
        summary["vram"] = "unmeasured"
        summary["_why_vram"] = no_rows_why
    else:
        per_segment = _per_segment_stats(
            rows, tokens_per_round=tokens_per_round, spec=spec,
        )
        # Overall growth tokens/sec is weighted by the non-boundary rounds.
        complete_segments = [
            segment
            for segment in per_segment.values()
            if isinstance(segment.get("total_seconds"), (int, float))
            and int(segment.get("round_count", 0)) > 0
        ]
        all_segments_complete = len(complete_segments) == len(per_segment)
        total_seconds = sum(
            float(segment["total_seconds"]) for segment in complete_segments
        )
        total_rounds = sum(
            int(segment["round_count"]) for segment in complete_segments
        )
        if all_segments_complete and total_seconds > 0 and total_rounds > 0:
            overall_tps: float | str = float(
                float(tokens_per_round) * total_rounds / total_seconds
            )
            overall_why = None
        else:
            overall_tps = "unmeasured"
            overall_why = "one or more growth segments lacks complete timing"
        per_segment_tps = {
            key: segment.get("tokens_per_second", "unmeasured")
            for key, segment in per_segment.items()
        }
        boundary_seconds = {
            key: segment.get("boundary_round_seconds", "unmeasured")
            for key, segment in per_segment.items()
        }
        tokens_per_second: dict[str, Any] = {
            "base": base_tps,
            "base_phase": base_tps,
            "overall": overall_tps,
            "growth_overall": overall_tps,
            "per_segment": per_segment_tps,
            "boundary_round_seconds": boundary_seconds,
        }
        if base_why is not None:
            tokens_per_second["_why_base"] = base_why
        if overall_why is not None:
            tokens_per_second["_why_overall"] = overall_why
        summary["tokens_per_second"] = tokens_per_second
        summary["round_drops"] = {
            "per_segment": per_segment,
        }
        summary["natural_trigger"] = _natural_trigger_stats(
            rows,
            records=records,
            event_log_present=_event_log_path(run_dir).exists(),
        )
        summary["vram"] = _vram_stats(rows)
    # ---- Tournament per-event from TournamentRecorder ----
    summary["tournament"] = _tournament_stats(run_dir)
    failures = _round_log_failure_report(run_dir, round_logger=round_logger)
    summary["round_log"] = {
        "write_failure_count": failures["count"],
        "last_write_failure": failures["last"],
    }
    summary["measurement_overhead"] = "unmeasured"
    summary["_why_measurement_overhead"] = (
        "the harness has no paired uninstrumented run for a percentage comparison"
    )
    # ---- Provenance ----
    summary["_provenance"] = {
        "spec": {
            "growth_events": int(spec.growth_events),
            "total_ceiling_seconds": float(spec.total_ceiling_seconds),
            "train_steps_per_round": int(spec.train_steps_per_round),
        },
        "round_log_path": str(_round_log_path(run_dir)),
        "event_log_path": str(_event_log_path(run_dir)),
        "n_round_rows": int(len(rows)),
        "n_event_records": int(len(records)),
        "base_tokens_per_second": base_tps,
        "driver_status": driver_status,
    }
    return summary


# ---------------------------------------------------------------------------
# Standalone CLI: write the summary to disk after a run.
# ---------------------------------------------------------------------------
def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "G5 measurement harness. Runs the KosuADriver with a "
            "reduced budget and produces g5_summary.json. The "
            "summary contains measurements only; it never carries "
            "a verdict."
        )
    )
    p.add_argument(
        "--run-dir", type=Path, required=True,
        help="Run directory (will be created if missing).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_dir = Path(args.run_dir)
    spec = build_g5_spec()
    # ``run_g5`` owns the write (DEFECT 1 fix). Do not re-serialise
    # here: that would either be a redundant second write (DEFECT 2(a))
    # or a serialisation under a different policy that loses the
    # ``_json_safe`` pass and lets ``allow_nan=False`` raise on
    # non-finite values (DEFECT 2(b)). The returned value is the
    # exact dict that was persisted; ``main`` only reports the path.
    run_g5(run_dir, spec=spec, device="cuda")
    out_path = run_dir / "g5_summary.json"
    print(f"[g5] wrote {out_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover -- CLI dispatch, exercised manually
    sys.exit(main())


__all__ = [
    "build_g5_spec",
    "compute_g5_summary",
    "main",
    "run_g5",
]
