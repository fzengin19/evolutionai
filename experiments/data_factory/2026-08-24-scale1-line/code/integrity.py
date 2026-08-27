"""Fail loudly, and in the right order.

Protocol section 4.12. An event is validated before its rows are accepted, and
the validator RAISES on an inconsistency in the RECORD while merely FLAGGING a
fact about the run. That distinction is the whole design:

* a short pool, a stratum shortfall, a rollback -- these are DATA. They are
  recorded with flags and the run continues.
* a missing winner, a probability of 1.0 on a deterministic lane, a rung that
  vanished for no stated reason, a canary that did not read zero -- these are
  inconsistencies in the record, and continuing past one produces a campaign's
  worth of quietly wrong labels.

**How a fail-loud actually stops the run.** An exception raised inside the
recipe's own call is CAUGHT by the growth controller and converted into a
rollback -- so a naive raise would be silently downgraded to "that event rolled
back", which is exactly the quiet failure this line exists to prevent.
Therefore an integrity failure FIRST writes a halt marker and touches the stop
sentinel, and only THEN raises: the controller handles the exception as it
always does, and the run stops at the next round boundary with an unambiguous
reason on disk.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .lanes import Lane, ProbabilityOrigin, probability_is_wellformed
from .chunk_journal import verify_chunk_seal
from .row_contract import RANKING_RUNGS, MeasurementStatus, validate_row

HALT_MARKER_NAME = "integrity_halt.json"
STOP_SENTINEL_NAME = "stop"


class IntegrityFailure(RuntimeError):
    """The record is inconsistent. Raised only after the halt is on disk."""


@dataclass
class IntegrityReport:
    """What the validator found. Problems raise; flags do not."""

    problems: list[str] = field(default_factory=list)
    flags: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems

    def problem(self, message: str) -> None:
        self.problems.append(message)

    def flag(self, name: str, value: Any = True) -> None:
        self.flags[name] = value

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "problems": list(self.problems), "flags": dict(self.flags)}


def validate_event(
    *,
    candidate_rows: Sequence[Mapping[str, Any]],
    event_row: Mapping[str, Any] | None,
    opening_row: Mapping[str, Any] | None = None,
    store: Any = None,
    planned_rungs: Sequence[int] = tuple(int(rung) for rung in RANKING_RUNGS),
    executed_rungs: Mapping[int, int] = {},
    rung_shortfalls: Mapping[int, str] = {},
    canary: Mapping[str, Any] | None = None,
    used_preset_rotation: bool = False,
) -> IntegrityReport:
    """Validate one completed event. Does not raise -- see `halt`.

    Args:
        candidate_rows: every row the event wrote.
        event_row: the event's closing row.
        store: the section 6.2 side store. Supplied, the pass also checks
            that each row's sealed chunks CONCATENATE to the series beside
            them (section 6.7) -- the half of that check the row contract
            cannot make, because a validator cannot reach the store.
        opening_row: the event's OPENING row, which carries the section 6.5
            growth-moment block. Checked here because nothing checked it
            before: the opening row was written and never read back, so a
            trigger observation that went missing would have been invisible.
        planned_rungs: the ranking rungs this event was supposed to run.
        executed_rungs: horizon -> number of candidates actually probed.
        rung_shortfalls: horizon -> the explicit reason a rung did not run.
            Under H1 the ONLY legitimate reason is an empty eligible pool; a
            ladder truncated for any other reason is a bug, not a budget
            outcome.
        canary: the null canary's reading for this event.
        used_preset_rotation: whether a preset-rotation fallback was taken.
            Checked independently of the probe count because a silent rotation
            fallback is a defect this project has already been bitten by, and
            two independent checks for one failure is the appropriate response
            to having been bitten.
    """
    report = IntegrityReport()

    if not candidate_rows:
        report.problem("no candidate was probed in this event")
    if used_preset_rotation:
        report.problem(
            "a preset-rotation fallback was used; the event did not probe the "
            "pool it was supposed to"
        )

    _check_growth_moment(opening_row, report)

    if event_row is None:
        report.problem("the event has no closing row")
    else:
        if not event_row.get("winner"):
            report.problem("the event declared no winner")
        elif event_row.get("winner_horizon") not in {int(r) for r in RANKING_RUNGS}:
            report.problem(
                f"the winner came from horizon {event_row.get('winner_horizon')!r}, "
                "which is not a ranking rung; only the ranking rungs may "
                "produce a winner"
            )

    for horizon in planned_rungs:
        probed = int(executed_rungs.get(int(horizon), 0))
        if probed > 0:
            continue
        reason = rung_shortfalls.get(int(horizon))
        if reason is None:
            report.problem(
                f"rung N={horizon} was planned but neither executed nor "
                "recorded as a shortfall; under H1 there is no budget that "
                "could have truncated it, so this is a bug"
            )
        elif reason != "empty_eligible_pool":
            report.problem(
                f"rung N={horizon} did not run for reason {reason!r}; the only "
                "legitimate reason is an empty eligible pool"
            )
        else:
            report.flag(f"rung_{horizon}_empty_eligible_pool")

    if canary is None:
        report.problem("the null canary did not run")
    elif not canary.get("passed"):
        report.problem(
            f"the null canary did not read zero: {canary.get('detail') or 'no detail'}"
        )

    for row in candidate_rows:
        _validate_candidate_row(row, report, store=store)

    return report


def _validate_candidate_row(
    row: Mapping[str, Any], report: IntegrityReport, *, store: Any = None
) -> None:
    candidate_id = row.get("candidate_id", "<unidentified>")

    ok, why = validate_row(dict(row))
    if not ok:
        report.problem(f"row for {candidate_id}: {why}")
        return

    if store is not None and isinstance(row.get("probe"), dict):
        ok, why = verify_chunk_seal(row["probe"], store)
        if not ok:
            report.problem(f"row for {candidate_id}: {why}")
            return

    # A probe that does not give the memory back corrupts every event after
    # it, slowly: the next candidate starts higher and looks more expensive
    # than it is. A flag rather than a halt -- halts are pre-registered, and a
    # threshold invented here would be a constant living in code.
    trace = (row.get("cost") or {}).get("memory_trace") or {}
    if trace.get("leaked"):
        # Keyed by candidate AND horizon. One candidate appears at several
        # rungs, so a key of the id alone would keep only the last write and a
        # repeat offender would be summarised as one leak. The rows still
        # carry the truth, but the flag is what a human reads, and a summary
        # that silently drops occurrences is this line's own defect in
        # miniature.
        leaks = dict(report.flags.get("memory_leaks", {}))
        stage = (row.get("observation_context") or {}).get("stage_value")
        leaks[f"{candidate_id}@N{stage}"] = int(trace.get("leak_bytes") or 0)
        report.flag("memory_leaks", leaks)

    selection = row["selection_context"]
    try:
        lane = Lane(selection["lane"])
    except ValueError:
        report.problem(f"row for {candidate_id}: lane {selection['lane']!r} is not typed")
        return

    try:
        origin = ProbabilityOrigin(selection["probability_origin"])
    except (KeyError, ValueError):
        return "selection_context.probability_origin is not a typed origin"
    ok, why = probability_is_wellformed(
        lane, selection["inclusion_probability"], origin
    )
    if not ok:
        report.problem(f"row for {candidate_id}: {why}")

    if int(selection.get("stratum_shortfall", 0)) > 0:
        report.flag("stratum_shortfall", True)

    # Everything that did not advance must say why. Protocol H4: nothing is
    # silently dropped, and "did not advance" and "was capped out" are
    # different facts with different meanings for any coverage analysis.
    if row.get("attrition_reason") is None and row.get("advanced") is False:
        report.problem(
            f"row for {candidate_id}: the candidate did not advance and carries "
            "no attrition or displacement reason"
        )


def check_attempts(rows: Sequence[Mapping[str, Any]]) -> IntegrityReport:
    """Attempt stamps must be internally consistent, and multi-attempt cells
    REPORTED rather than quietly deduplicated."""
    from .ledger import collides, key_of

    report = IntegrityReport()

    # Key every row first, reporting the ones that cannot be keyed. An
    # unkeyable row is a finding in its own right, and it must not prevent the
    # rest of the check from running -- otherwise one malformed row would hide
    # every other problem in the event.
    cells: dict[tuple, list[int]] = {}
    keyable: list[Mapping[str, Any]] = []
    for row in rows:
        try:
            key = key_of(dict(row))
        except ValueError as exc:
            report.problem(f"unkeyable row: {exc}")
            continue
        keyable.append(row)
        cells.setdefault(key.cell, []).append(key.attempt_index)

    duplicates = collides(keyable)
    if duplicates:
        report.problem(
            f"{len(duplicates)} rows share a full key; two measurements claim "
            "to be the same attempt and no reader can tell them apart"
        )

    multi = {cell: sorted(attempts) for cell, attempts in cells.items() if len(attempts) > 1}
    if multi:
        report.flag("multi_attempt_cells", len(multi))
        for cell, attempts in multi.items():
            expected = list(range(len(attempts)))
            if sorted(attempts) != expected:
                report.problem(
                    f"cell {cell} has attempt indices {sorted(attempts)}; they "
                    f"must be consecutive from zero, got gaps or repeats"
                )
    return report


def halt(
    *,
    run_directory: Path | str,
    report: IntegrityReport,
    event_index: int,
    detail: str = "",
) -> None:
    """Write the halt marker, touch the stop sentinel, THEN raise.

    The order is the point. The controller catches whatever this raises and
    converts it into a rollback, so the marker and the sentinel are what
    actually stop the run -- at the next round boundary, with an unambiguous
    reason on disk. Reversing the order would leave a run that quietly
    continued past a broken instrument.
    """
    directory = Path(run_directory)
    directory.mkdir(parents=True, exist_ok=True)

    marker = directory / HALT_MARKER_NAME
    marker.write_text(
        json.dumps(
            {
                "event_index": int(event_index),
                "detail": detail,
                **report.as_dict(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (directory / STOP_SENTINEL_NAME).touch()

    raise IntegrityFailure(
        f"integrity failure at event {event_index}: "
        + "; ".join(report.problems)
        + f". A halt marker was written to {marker} and the stop sentinel was "
        "touched, so the run stops at the next round boundary even though the "
        "growth controller will catch this exception and record a rollback."
    )


def enforce(
    *, run_directory: Path | str, report: IntegrityReport, event_index: int
) -> IntegrityReport:
    """Raise via `halt` unless the report is clean."""
    if not report.ok:
        halt(run_directory=run_directory, report=report, event_index=event_index)
    return report


def _check_growth_moment(
    opening_row: Mapping[str, Any] | None, report: IntegrityReport
) -> None:
    """Section 6.5, checked on the row that carries it.

    Two different failures, and they are kept apart on purpose. A block that
    is STRUCTURALLY broken is a problem: the event wrote something the schema
    does not describe, and nothing downstream can read it. A block that is
    structurally fine and reports `not_measurable` with a reason is a FLAG:
    while `admission` is unwritten that is the honest state of the line, and
    turning it into a problem would make this guard block work rather than
    catch a defect. Section 12's gate is where the flag becomes a bar to
    running a tour.
    """
    if opening_row is None:
        report.problem("the event has no opening row, so no growth moment was recorded")
        return
    block = opening_row.get("growth_moment")
    if not isinstance(block, dict):
        report.problem("the opening row carries no growth-moment block")
        return
    for name in ("trigger", "segment_history", "optimizer_moments"):
        part = block.get(name)
        if not isinstance(part, dict) or "status" not in part:
            report.problem(f"the growth-moment block has no {name} section")
            continue
        if part.get("status") == MeasurementStatus.MEASURED.value:
            continue
        reason = str(part.get("reason", "")).strip()
        if not reason:
            report.problem(
                f"growth_moment.{name} is not measured and gives no reason; an "
                "absent measurement that does not say why is indistinguishable "
                "from one nobody attempted"
            )
            continue
        report.flag(f"growth_moment_{name}_unobserved", reason)
