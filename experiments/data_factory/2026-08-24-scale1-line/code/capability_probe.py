"""Minimal-pair capability scoring against the LIVE in-memory network.

Protocol section 5.F. This is the only recorded family that evaluates the
model's OUTPUT independently of the training objective: a block can lower loss
without moving grammar accuracy at all, or the reverse, and no loss-derived
number can tell those apart.

Forward passes only -- no training, no gradients. The network is scored in
memory rather than from a checkpoint on disk, because a probe candidate has no
checkpoint.

**Power, stated up front and carried in every row.** The individual Turkish
sets are TOO SMALL to be labels on their own: at 20-28 pairs the standard
error near chance is roughly 0.10, a two-sigma band of about twenty accuracy
points. They are recorded as DIAGNOSTICS. The primary Turkish signal is the
POOLED score over all four sets, and even that is only usable as a trend
across many events, never as a single-candidate verdict. Every field carries
its own n and standard error so no downstream analysis can forget this.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .preregistration import PREREGISTRATION_ID  # noqa: F401  (provenance anchor)
from .row_contract import (
    CAPABILITY_LARGE_SETS,
    CAPABILITY_POOLED_SET,
    CAPABILITY_SMALL_SETS,
    Horizon,
    MeasurementStatus,
    capability_sets_for_horizon,
)

#: The set names and the schedule are the ROW CONTRACT's, read here rather
#: than restated. The contract is what refuses a row that skipped a scheduled
#: set, so a second copy of the schedule in the scorer could only ever drift
#: away from the thing enforcing it -- and "realized gain" already taught this
#: line what happens when one quantity lives in two modules.
SMALL_SET_NAMES: tuple[str, ...] = CAPABILITY_SMALL_SETS
LARGE_SET_NAMES: tuple[str, ...] = CAPABILITY_LARGE_SETS
POOLED_TURKISH_NAME = CAPABILITY_POOLED_SET

#: A forced binary choice between two sentences: chance is one half.
CHANCE_BASELINE = 0.5


def sets_for_horizon(horizon: Horizon | int) -> tuple[str, ...]:
    """Which sets are SCORED at a horizon (protocol section 5.F).

    The pooled score is derived from the four Turkish sets rather than scored,
    so it is not in this list; the contract's `capability_sets_for_horizon`
    includes it, because a row must carry it.
    """
    return tuple(
        name
        for name in capability_sets_for_horizon(horizon)
        if name != POOLED_TURKISH_NAME
    )


@dataclass(frozen=True)
class SetScore:
    """One set's reading, with everything needed to judge whether it means
    anything at this sample size."""

    name: str
    n_pairs: int
    n_scored: int
    accuracy: float | None
    chance_baseline: float
    standard_error: float | None
    delta_vs_base: float | None
    adequately_powered: bool
    #: One record per pair, kept rather than collapsed (protocol section 6.2).
    #: Every number in here is computed on the way to `accuracy` and was
    #: previously thrown away at the moment it existed -- which made this the
    #: cheapest unclaimed measurement in the line. Accuracy answers "how often
    #: was the model right"; these answer "by how much, on which pair, and
    #: which ones could not be scored at all", and margin distribution and
    #: calibration are derivable from them offline.
    pairs: tuple["PairRecord", ...] = ()

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["pairs"] = [record.as_dict() for record in self.pairs]
        return payload

    def without_pairs(self) -> "SetScore":
        """The same reading with the per-pair records dropped.

        For the large sets, whose records go to the side store and are
        referenced by hash instead of carried in the row.
        """
        return replace(self, pairs=())


@dataclass(frozen=True)
class PairRecord:
    """One minimal pair's full result.

    `index` identifies the pair within its set and is stable for a fixed set
    file, so a record joins back to the sentence that produced it without
    storing the sentence -- the pair file is on disk and unchanged.

    `dropped_reason` is non-empty exactly when the pair could not be scored. A
    dropped pair is NOT a wrong answer and must never be counted as one: the
    model was not asked a question it got wrong, it was asked a question that
    produced no reading.
    """

    index: int
    good_score: float | None
    bad_score: float | None
    margin: float | None
    correct: bool | None
    dropped_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def standard_error(accuracy: float, n: int) -> float | None:
    """Binomial standard error. `None` when there is nothing to estimate from."""
    if n <= 0:
        return None
    p = min(1.0, max(0.0, float(accuracy)))
    return math.sqrt(p * (1.0 - p) / n)


def is_adequately_powered(n_pairs: int) -> bool:
    """Whether a set may be read as a single-measurement label.

    The threshold follows from the stated power argument rather than taste:
    at 100 pairs the standard error near chance is 0.05, which is the level
    the pooled Turkish signal reaches. Below that a single reading cannot
    separate a real effect from noise.
    """
    return int(n_pairs) >= 100


def load_pairs(directory: Path | str, name: str) -> list[Mapping[str, str]]:
    """Read one minimal-pair set. `good` must score higher than `bad`."""
    path = Path(directory) / f"{name}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    pairs = payload.get("pairs")
    if not pairs:
        raise ValueError(f"{path} carries no pairs")
    return list(pairs)


def score_set(
    *,
    name: str,
    pairs: Sequence[Mapping[str, str]],
    score_texts: Callable[[Sequence[str]], Sequence[float]],
    base_accuracy: float | None = None,
) -> SetScore:
    """Score one set with a caller-supplied text scorer.

    `score_texts` maps a batch of texts to length-normalized log-probabilities
    under the live network. It is injected rather than built here so this
    module stays pure and testable, and so the probe runner owns the device,
    the precision and the batching in one place.

    A pair contributes only when BOTH of its sentences score finitely. A pair
    dropped for a non-finite score is excluded from `n_scored` rather than
    counted as a failure -- an unmeasurable pair is not a wrong answer.
    """
    texts: list[str] = []
    for pair in pairs:
        texts.append(str(pair["good"]))
        texts.append(str(pair["bad"]))
    scores = list(score_texts(texts))
    if len(scores) != len(texts):
        raise ValueError(
            f"scorer returned {len(scores)} scores for {len(texts)} texts"
        )

    correct = 0
    scored = 0
    records: list[PairRecord] = []
    for index in range(0, len(scores), 2):
        good, bad = scores[index], scores[index + 1]
        pair_index = index // 2
        if not (math.isfinite(good) and math.isfinite(bad)):
            records.append(
                PairRecord(
                    index=pair_index,
                    good_score=good if math.isfinite(good) else None,
                    bad_score=bad if math.isfinite(bad) else None,
                    margin=None,
                    correct=None,
                    dropped_reason="a sentence scored non-finite",
                )
            )
            continue
        scored += 1
        is_correct = good > bad
        if is_correct:
            correct += 1
        records.append(
            PairRecord(
                index=pair_index,
                good_score=float(good),
                bad_score=float(bad),
                # Signed toward the model being RIGHT. A reader comparing two
                # candidates needs to know how far apart the sentences were,
                # not merely which side won: a pair decided by 1e-6 and one
                # decided by 3.0 are the same bit and very different evidence.
                margin=float(good) - float(bad),
                correct=is_correct,
            )
        )

    accuracy = (correct / scored) if scored else None
    return SetScore(
        name=name,
        n_pairs=len(pairs),
        n_scored=scored,
        accuracy=accuracy,
        chance_baseline=CHANCE_BASELINE,
        standard_error=(
            standard_error(accuracy, scored) if accuracy is not None else None
        ),
        delta_vs_base=(
            accuracy - float(base_accuracy)
            if accuracy is not None and base_accuracy is not None
            else None
        ),
        adequately_powered=is_adequately_powered(scored),
        pairs=tuple(records),
    )


def pool_turkish(scores: Sequence[SetScore]) -> SetScore:
    """The primary Turkish signal: one score over all four small sets.

    Pooled at the PAIR level, not by averaging four accuracies: averaging
    would weight a 20-pair set the same as a 28-pair one and would make the
    standard error impossible to state honestly.
    """
    small = [score for score in scores if score.name in SMALL_SET_NAMES]
    n_scored = sum(score.n_scored for score in small)
    n_pairs = sum(score.n_pairs for score in small)
    if n_scored == 0:
        return SetScore(
            name=POOLED_TURKISH_NAME,
            n_pairs=n_pairs,
            n_scored=0,
            accuracy=None,
            chance_baseline=CHANCE_BASELINE,
            standard_error=None,
            delta_vs_base=None,
            adequately_powered=False,
        )
    correct = sum(
        (score.accuracy or 0.0) * score.n_scored
        for score in small
        if score.accuracy is not None
    )
    accuracy = correct / n_scored
    deltas = [s.delta_vs_base for s in small if s.delta_vs_base is not None]
    return SetScore(
        name=POOLED_TURKISH_NAME,
        n_pairs=n_pairs,
        n_scored=n_scored,
        accuracy=accuracy,
        chance_baseline=CHANCE_BASELINE,
        standard_error=standard_error(accuracy, n_scored),
        delta_vs_base=(sum(deltas) / len(deltas)) if deltas else None,
        adequately_powered=is_adequately_powered(n_scored),
    )


def as_row_block(
    scores: Sequence[SetScore],
    *,
    store_large_pairs: Callable[[str, Sequence[PairRecord]], Any] | None = None,
) -> dict[str, Any]:
    """The capability block one row carries.

    The pooled Turkish score is added here rather than by the caller, so a row
    can never carry the four diagnostics without the signal they are
    diagnostics for.

    Where the per-pair records go is decided by SET SIZE, per protocol section
    6.2: the four small Turkish sets keep theirs in the row, where they can be
    read without tooling; `blimp` and `turblimp` are thousands of pairs each,
    so theirs go to the side store and the row keeps a reference.

    `store_large_pairs` is injected rather than built here to keep this module
    pure and testable. When it is absent the large sets' records are DROPPED
    from the row and the block says so in `large_set_pairs`, because silently
    inlining thousands of records would bloat every row, and silently
    discarding them without a note is the failure this whole section exists to
    prevent.
    """
    pooled = pool_turkish(scores)
    everything = list(scores) + ([pooled] if pooled.n_pairs else [])
    references: dict[str, Any] = {}
    carried: list[SetScore] = []
    for score in everything:
        if score.name in LARGE_SET_NAMES and score.pairs:
            if store_large_pairs is not None:
                references[score.name] = store_large_pairs(score.name, score.pairs)
            else:
                references[score.name] = {
                    "status": MeasurementStatus.NOT_MEASURABLE.value,
                    "reason": (
                        "no side store was supplied, so this set's per-pair "
                        "records were not retained"
                    ),
                }
            carried.append(score.without_pairs())
        else:
            carried.append(score)
    return {
        "status": MeasurementStatus.MEASURED.value,
        "reason": "",
        "sets": {score.name: score.as_dict() for score in carried},
        "large_set_pairs": references,
        "primary_turkish_signal": POOLED_TURKISH_NAME,
        "diagnostic_only": list(SMALL_SET_NAMES),
        # Absolute accuracy may be inflated by evaluation-set contamination --
        # blimp is published and the corpus is web text. The DELTA against the
        # frozen base is what this line records, and contamination moves both
        # arms. Stated on the row so the caveat travels with the number.
        "absolute_accuracy_may_be_contaminated": True,
    }
