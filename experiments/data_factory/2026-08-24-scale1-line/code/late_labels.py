"""The two labels that only exist because the chain is SERIAL.

Protocol section 5.G. These have no counterpart in a parallel-island campaign
and are arguably the most honest available measures of "was this a good thing
to add" -- they are measured on the real chain, after the block committed,
rather than on a probe that was thrown away.

Both are pinned to exact row-level definitions here, because "realized gain"
is the kind of phrase that quietly becomes three different numbers in three
modules.
"""
from __future__ import annotations

import math

from dataclasses import dataclass, asdict
from typing import Mapping, Sequence


@dataclass(frozen=True)
class SerialLabels:
    """One committed block's serial outcome."""

    segment_persistence_rounds: int | None
    persistence_censored: bool
    realized_validation_gain: float | None
    chain_depth_at_commit: int
    committing_segment_index: int

    def as_row_block(self) -> dict[str, object]:
        return asdict(self)


def segment_persistence(
    *,
    committing_segment_index: int,
    round_rows: Sequence[Mapping[str, object]],
    tour_sealed: bool,
) -> tuple[int | None, bool]:
    """How many rounds the segment AFTER the commit carried.

    The definition, stated once: the count of rounds carried by the segment
    whose index is one greater than the segment in which this block committed.
    The segment index advances on commit only and does not reset on rollback,
    so the join is durable.

    Right-CENSORED for the last committed block of a tour: there is no
    following segment, so the row carries the partial observed length and a
    censoring flag. Any later analysis must treat it as censored rather than
    as a short segment -- the difference is the whole content of the label.
    """
    following = int(committing_segment_index) + 1
    rounds = [
        row for row in round_rows if int(row.get("segment_index", -1)) == following
    ]
    if not rounds:
        return (None, True)
    # A tour that has not sealed may still add rounds to this segment, so the
    # count observed so far is a lower bound, not the final length.
    return (len(rounds), not tour_sealed)


def realized_validation_gain(
    *,
    committing_segment_index: int,
    round_rows: Sequence[Mapping[str, object]],
) -> float | None:
    """`val_loss` at the end of the committing segment minus at the start of
    the next one.

    POSITIVE means the chain improved across the boundary. Null while the next
    segment does not exist yet, and NEVER imputed: an absent gain and a zero
    gain mean different things, and imputing would turn "we do not know yet"
    into "it did not help".

    This is also the home of the historical catalog's "long-horizon validation
    improvement". It is recorded here once and only here, so no analysis can
    treat the same measurement as two independent labels.
    """
    committing = _segment_rows(round_rows, int(committing_segment_index))
    following = _segment_rows(round_rows, int(committing_segment_index) + 1)
    if not committing or not following:
        return None
    before = _validation_loss(committing[-1])
    after = _validation_loss(following[0])
    if before is None or after is None:
        return None
    return before - after


def _segment_rows(
    round_rows: Sequence[Mapping[str, object]], segment_index: int
) -> list[Mapping[str, object]]:
    rows = [
        row for row in round_rows if int(row.get("segment_index", -1)) == segment_index
    ]
    return sorted(rows, key=lambda row: int(row.get("round_index", 0)))


def _validation_loss(row: Mapping[str, object]) -> float | None:
    """The row's validation loss, or None when there is not a real one.

    NaN and infinity are what a DIVERGED run writes here, so this is a
    certainty rather than an edge case. Passing one through would be worse
    than the imputation this module refuses to do: an imputed number is at
    least inert, while a NaN propagates through every mean, correlation and
    rank it touches and turns a whole tour's late labels into NaN. "Not
    measurable" is a fact the dataset can carry; NaN is not.
    """
    value = row.get("val_loss")
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def build(
    *,
    committing_segment_index: int,
    chain_depth_at_commit: int,
    round_rows: Sequence[Mapping[str, object]],
    tour_sealed: bool,
) -> SerialLabels:
    """Both serial labels for one committed block."""
    persistence, censored = segment_persistence(
        committing_segment_index=committing_segment_index,
        round_rows=round_rows,
        tour_sealed=tour_sealed,
    )
    return SerialLabels(
        segment_persistence_rounds=persistence,
        persistence_censored=censored,
        realized_validation_gain=realized_validation_gain(
            committing_segment_index=committing_segment_index,
            round_rows=round_rows,
        ),
        chain_depth_at_commit=int(chain_depth_at_commit),
        committing_segment_index=int(committing_segment_index),
    )
