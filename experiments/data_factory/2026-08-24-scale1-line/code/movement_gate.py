"""Does each family MEASURE, or does it only record? (protocol section 12, phase B)

Section 17 lists four defects of exactly one shape: a field that is populated,
a row that validates, a suite that is green, and a measurement that never
happened. A gate that asks "is the field present" has already been shown not
to work here, four times.

So this gate asks a different question. A real measurement MOVES: across
candidates, because a hundred generated blocks are not the same block; and
across steps, because a block being trained is not the same block it was
fifty steps ago. A family whose values are identical everywhere is either
measuring a constant or measuring nothing, and the two look the same in the
data -- which is why the gate reports the finding rather than deciding what
it means.

Two things it deliberately does NOT do:

* it does not decide a threshold for "enough movement". A variance floor
  would be a constant living in code, and section 9 says why that is
  forbidden. It asks whether the values are ALL IDENTICAL, which needs no
  threshold and is exactly the shape the four recorded defects took;
* it does not certify rows it was not given enough of. A gate run over three
  rows from a stub proves the stub moves.

**Where the rows come from is the whole validity of this gate.** Rows written
by a stub move because the stub says so. The section 12 gate runs on rows from
a real event, and `certify` refuses a cohort too small to be one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .row_contract import STEP_ALIGNED_SERIES, MeasurementStatus

#: The smallest cohort this gate will certify. Not a statistical threshold --
#: it is the smallest number of candidates a REAL event probes at its deepest
#: rung, so anything smaller cannot have come from one.
MINIMUM_COHORT = 4

#: Series the gate does not require to move, each with the reason it does not.
#:
#: The principle, because a blanket exemption list that grows by habit is how
#: a gate stops working: these are STATUS FLAGS, not measurements. A gradient
#: RMS that never changes is a dead instrument. A "did this step abort" flag
#: that never changes is a HEALTHY RUN, and requiring it to move would mean
#: requiring the probe to fail. Their aliveness is proved somewhere else and
#: the entry says where -- by the engine tests, which show each flag changing
#: when the condition it reports actually occurs. That is the right place for
#: it: a cohort cannot prove a flag works without a cohort that broke.
CONSTANT_BY_DESIGN: Mapping[str, str] = {
    "loss_status_series": (
        "a clean probe measures every step; proved alive by "
        "test_engine_observation.py::"
        "test_a_nonfinite_gradient_is_recorded_as_a_discarded_step_not_a_zero_loss"
    ),
    "step_abort_reason_series": (
        "a clean probe aborts nothing; proved alive by the same engine test as "
        "loss_status_series"
    ),
    "grad_finite_series": (
        "a clean probe's gradients are all finite; proved alive by "
        "test_engine_observation.py::"
        "test_a_nonfinite_gradient_is_recorded_as_a_discarded_step_not_a_zero_loss"
    ),
    "grad_clipped_series": (
        "a clean probe may clip nothing; proved alive by "
        "test_engine_observation.py::"
        "test_the_guard_records_the_true_norm_even_when_it_clips"
    ),
    "grad_observation_reason_series": (
        "a clean probe's guard has nothing to report"
    ),
    "window_tokens_series": (
        "the batch is pinned and autofit is off (H9), so a moving token count "
        "would itself be the defect"
    ),
    "lr_source_series": (
        "one optimizer reads the learning rate for a whole probe; a moving "
        "source would mean the reading changed where it came from mid-probe"
    ),
}


@dataclass(frozen=True)
class FamilyVerdict:
    name: str
    moves_across_candidates: bool
    moves_across_steps: bool | None
    detail: str

    @property
    def ok(self) -> bool:
        return self.moves_across_candidates and self.moves_across_steps is not False


@dataclass
class MovementReport:
    verdicts: list[FamilyVerdict] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.refusals and all(v.ok for v in self.verdicts)

    def failures(self) -> list[FamilyVerdict]:
        return [v for v in self.verdicts if not v.ok]

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "refusals": list(self.refusals),
            "verdicts": [
                {
                    "name": v.name,
                    "moves_across_candidates": v.moves_across_candidates,
                    "moves_across_steps": v.moves_across_steps,
                    "detail": v.detail,
                }
                for v in self.verdicts
            ],
        }


def certify(rows: Sequence[Mapping[str, Any]]) -> MovementReport:
    """Every family, checked for movement across a cohort of real rows."""
    report = MovementReport()
    probed = [
        row
        for row in rows
        if isinstance(row.get("probe"), dict)
        and row["probe"].get("probe_status") == "completed"
    ]
    if len(probed) < MINIMUM_COHORT:
        report.refusals.append(
            f"{len(probed)} completed probes is fewer than {MINIMUM_COHORT}; a "
            "gate run over a handful of rows proves whatever wrote them moves, "
            "which is the question it exists to avoid answering"
        )
        return report

    for name in STEP_ALIGNED_SERIES:
        report.verdicts.append(_series_verdict(name, probed))
    report.verdicts.append(_scalar_verdict(
        "representation", probed,
        lambda row: (row.get("representation") or {}).get("input_output_cosine"),
    ))
    report.verdicts.append(_scalar_verdict(
        "cost.memory", probed,
        lambda row: ((row.get("cost") or {}).get("memory") or {}).get("peak_reserved_bytes"),
    ))
    report.verdicts.append(_scalar_verdict(
        "capability", probed, _pooled_capability
    ))
    return report


def _series_verdict(
    name: str, rows: Sequence[Mapping[str, Any]]
) -> FamilyVerdict:
    if name in CONSTANT_BY_DESIGN:
        return FamilyVerdict(
            name=name,
            moves_across_candidates=True,
            moves_across_steps=None,
            detail=f"constant by design: {CONSTANT_BY_DESIGN[name]}",
        )
    per_row = [_flatten(row["probe"].get(name) or []) for row in rows]
    present = [values for values in per_row if values]
    if not present:
        return FamilyVerdict(
            name=name,
            moves_across_candidates=False,
            moves_across_steps=False,
            detail="every row carries an empty series: the family records nothing",
        )
    across_steps = any(_moves(values) for values in present)
    firsts = [values[0] for values in present]
    across_candidates = _moves(firsts)
    detail = ""
    if not across_candidates:
        detail = (
            f"every candidate reports {firsts[0]!r} at step 0: the reading does "
            "not depend on the candidate"
        )
    elif not across_steps:
        detail = "no candidate's series changes across its own steps"
    return FamilyVerdict(
        name=name,
        moves_across_candidates=across_candidates,
        moves_across_steps=across_steps,
        detail=detail,
    )


def _scalar_verdict(name: str, rows, read) -> FamilyVerdict:
    values = [read(row) for row in rows]
    measurable = [v for v in values if v is not None and _finite(v)]
    if not measurable:
        return FamilyVerdict(
            name=name,
            moves_across_candidates=False,
            moves_across_steps=None,
            detail="no row carries a readable value: the family records nothing",
        )
    moves = _moves(measurable)
    return FamilyVerdict(
        name=name,
        moves_across_candidates=moves,
        moves_across_steps=None,
        detail=(
            ""
            if moves
            else f"every candidate reports {measurable[0]!r}: the reading does "
            "not depend on the candidate"
        ),
    )


def _pooled_capability(row: Mapping[str, Any]) -> float | None:
    """The pooled Turkish accuracy, which section 5.F names as the primary
    signal. Read by the name the block itself declares rather than by a
    constant repeated here: the block says which set is primary, and a second
    copy of that name would be a second thing to keep in step."""
    capability = row.get("capability") or {}
    if capability.get("status") != MeasurementStatus.MEASURED.value:
        return None
    sets = capability.get("sets")
    if not isinstance(sets, dict):
        return None
    primary = sets.get(capability.get("primary_turkish_signal"))
    if not isinstance(primary, dict):
        return None
    return primary.get("accuracy")


def _flatten(series: Iterable[Any]) -> list[Any]:
    out: list[Any] = []
    for entry in series:
        if isinstance(entry, list):
            out.extend(entry)
        else:
            out.append(entry)
    return out


def _moves(values: Sequence[Any]) -> bool:
    """Whether the values are not all identical.

    No threshold, deliberately: a variance floor would be a constant living in
    code, and the four recorded defects were not near-constant readings, they
    were IDENTICAL ones. Non-finite entries are ignored rather than counted as
    variation -- a series that alternates between NaN and NaN is not moving.
    """
    finite = [v for v in values if _finite(v)]
    if len(finite) < 2:
        return False
    first = finite[0]
    return any(v != first for v in finite[1:])


def _finite(value: Any) -> bool:
    if isinstance(value, str):
        return True
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


__all__ = [
    "certify",
    "MovementReport",
    "FamilyVerdict",
    "MINIMUM_COHORT",
    "CONSTANT_BY_DESIGN",
]
