"""One round of the chain's own training, recorded (protocol section 6.6).

`late_labels` derives both serial labels from round rows and reads three
fields out of them: `segment_index`, `round_index` and `val_loss`. Nothing
produced those rows. That is the smaller half of the gap; the larger half is
that a producer written against its only consumer would have carried exactly
those three fields, and the label set would then be frozen at collection time
rather than at analysis time -- which is the one thing section 5.G exists to
avoid.

One continuous stream, not a stream per commit. The chain is serial, so every
round belongs to exactly one segment and a block committed at segment K has
its post-commit life in the rounds whose segment index exceeds K's. One stream
serves every committed block at once, and the boundary stays where section 6.5
put it: 6.5 records the growth MOMENT, 5.G CONSUMES this stream, and the
stream is neither -- it is the tour's record of its own training.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .growth_moment import TriggerObservation, unobserved_trigger

#: Every field a round record carries. Named so a validator can check the
#: record against the schedule of section 6.6 rather than against whatever
#: the writer happened to emit.
ROUND_RECORD_FIELDS: tuple[str, ...] = (
    "round_index",
    "segment_index",
    "global_step",
    "tokens_consumed",
    "train_loss",
    "val_loss",
    "val_evaluated_at_step",
    "admission",
    "committed_block_gates",
)


@dataclass(frozen=True)
class RoundRecord:
    """What one round of the chain leaves behind.

    Args:
        round_index: the round counter.
        segment_index: which segment this round belongs to. Advances on
            commit only and never resets on rollback, which is what makes the
            join to a committed block durable.
        global_step: the true global optimizer step.
        tokens_consumed: tokens consumed by training so far.
        train_loss: the round's train-window loss.
        val_loss: the validation loss, or `None` when validation did not run
            this round. Never imputed and never a placeholder zero.
        val_evaluated_at_step: the step the validation above was measured at.
            Required whenever there is a validation loss: a value with no
            evaluated-at index cannot be paired with anything later.
        admission: the round's own trigger evaluation. The SAME type section
            6.5 defines, because the rule is evaluated every round and two
            shapes for one reading is two schemas to keep in step forever.
        committed_block_gates: the gate value of every committed block, keyed
            by block. A block whose gate decays toward zero over the rounds
            after its commit has been rejected by the chain in a way no label
            derived from validation loss can see.
    """

    round_index: int
    segment_index: int
    global_step: int
    tokens_consumed: int
    train_loss: float | None
    val_loss: float | None = None
    val_evaluated_at_step: int | None = None
    admission: TriggerObservation | None = None
    committed_block_gates: Mapping[str, float] = field(default_factory=dict)
    admission_reason: str = "no admission rule reported an observation"

    def __post_init__(self) -> None:
        if self.val_loss is not None and self.val_evaluated_at_step is None:
            raise ValueError(
                "a validation loss with no evaluated-at step cannot be paired "
                "with anything later; validation does not run every round, so "
                "the index is the only thing that says which round it belongs to"
            )

    def as_row(self) -> dict[str, Any]:
        return {
            "round_index": int(self.round_index),
            "segment_index": int(self.segment_index),
            "global_step": int(self.global_step),
            "tokens_consumed": int(self.tokens_consumed),
            "train_loss": _optional_float(self.train_loss),
            "val_loss": _optional_float(self.val_loss),
            "val_evaluated_at_step": (
                None
                if self.val_evaluated_at_step is None
                else int(self.val_evaluated_at_step)
            ),
            "admission": (
                self.admission.as_row_value()
                if self.admission is not None
                else unobserved_trigger(self.admission_reason)
            ),
            "committed_block_gates": {
                str(k): float(v) for k, v in self.committed_block_gates.items()
            },
        }


class RoundStream:
    """Appends round records to the ledger stream of section 6.6.

    A thin writer on purpose. What it adds over a bare append is the refusal
    below: a stream whose round indices go backwards inside a segment cannot
    have its last row identified, and `realized_validation_gain` is defined as
    a boundary PAIR -- the last row of one segment against the first of the
    next. An out-of-order stream would silently pair the wrong two rounds.
    """

    def __init__(self, ledger: Any) -> None:
        """Args:
            ledger: an UNKEYED `Ledger` -- see its `keyed` argument. A round
                belongs to a segment, not to an event or a candidate, so it
                has no candidate key and must not be given an invented one.

        The watermark is read from the FILE, not started at nothing. An
        in-memory watermark protects only a stream written by one process:
        this line is built around resume -- attempt indices, torn tails -- so
        a tour restarted mid-way would construct a fresh stream over an
        existing file, start from `None`, and append a round that comes
        before rounds already on disk. That is the exact out-of-order pairing
        this class refuses, reopened by the one path most likely to take it.
        """
        self._ledger = ledger
        self._last = _last_key_on_disk(ledger)

    def append(self, record: RoundRecord) -> dict[str, Any]:
        key = (int(record.segment_index), int(record.round_index))
        if self._last is not None and key <= self._last:
            raise ValueError(
                f"round {key} follows {self._last}: the rounds stream must "
                "advance, because section 5.G pairs the LAST row of one "
                "segment with the FIRST of the next and an out-of-order "
                "stream pairs the wrong two rounds"
            )
        self._last = key
        row = record.as_row()
        self._ledger.append(row)
        return row


def segment_trajectories(
    rows: Sequence[Mapping[str, Any]], segment_index: int
) -> dict[str, list[Any]]:
    """The train and validation curves of one segment, out of the stream.

    This is the second path to numbers section 6.5 already records: its
    `SegmentHistory` is emitted by the decider when an event opens, and these
    are reconstructed from the stream afterwards. Different code, different
    time, same quantities -- so when they disagree one of them is wrong, and
    without both neither would ever be checked.

    Non-finite entries are dropped, and the comparison must drop them on the
    other side too -- which is why `comparable_trajectories` exists and is the
    only supported way to check the two against each other. A diverged round
    writes a NaN; the decider's history keeps it and this rebuild would not,
    so an UNFILTERED comparison would report a disagreement on a correct run.
    A gate that cries wolf is a gate that gets loosened by hand, which is the
    failure this line is least able to afford.
    """
    ordered = sorted(
        (row for row in rows if int(row.get("segment_index", -1)) == int(segment_index)),
        key=lambda row: int(row.get("round_index", 0)),
    )
    train_loss: list[float] = []
    train_steps: list[int] = []
    validation_loss: list[float] = []
    validation_steps: list[int] = []
    for row in ordered:
        value = row.get("train_loss")
        if value is not None and math.isfinite(float(value)):
            train_loss.append(float(value))
            train_steps.append(int(row.get("global_step", 0)))
        val = row.get("val_loss")
        if val is not None and math.isfinite(float(val)):
            validation_loss.append(float(val))
            validation_steps.append(int(row.get("val_evaluated_at_step", 0)))
    return {
        "segment_index": int(segment_index),
        "train_loss": train_loss,
        "train_steps": train_steps,
        "validation_loss": validation_loss,
        "validation_steps": validation_steps,
    }


def _optional_float(value: float | None) -> float | None:
    return None if value is None else float(value)


def comparable_trajectories(payload: Mapping[str, Any]) -> dict[str, list[Any]]:
    """One trajectory payload reduced to the entries the two paths can share.

    The only supported way to compare a section 6.5 `SegmentHistory` against a
    rebuild from this stream. Both sides go through here, so the NaN policy
    lives in ONE place instead of being remembered twice -- and a diverged
    round cannot make a correct run look like a disagreement.
    """
    result: dict[str, list[Any]] = {"segment_index": payload.get("segment_index")}
    for values_key, steps_key in (
        ("train_loss", "train_steps"),
        ("validation_loss", "validation_steps"),
    ):
        values = list(payload.get(values_key) or [])
        steps = list(payload.get(steps_key) or [])
        kept = [
            (value, step)
            for value, step in zip(values, steps)
            if value is not None and math.isfinite(float(value))
        ]
        result[values_key] = [value for value, _ in kept]
        result[steps_key] = [step for _, step in kept]
    return result


__all__ = [
    "RoundRecord",
    "RoundStream",
    "ROUND_RECORD_FIELDS",
    "segment_trajectories",
    "comparable_trajectories",
]


def _last_key_on_disk(ledger: Any) -> tuple[int, int] | None:
    """The highest (segment, round) already written, or `None` for a new file.

    A torn tail is skipped by the ledger's own reader, so a stream cut off
    mid-append resumes from its last COMPLETE round rather than refusing to
    open. Losing the whole stream to one truncated line would be the real
    damage (H3).
    """
    try:
        rows = list(ledger.read_all())
    except (AttributeError, OSError, ValueError):
        return None
    keys = [
        (int(row["segment_index"]), int(row["round_index"]))
        for row in rows
        if "segment_index" in row and "round_index" in row
    ]
    return max(keys) if keys else None
