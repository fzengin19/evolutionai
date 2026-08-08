"""Candidate-source assignment under a scale profile's mix policy (pilot protocol
2026-07-07, task 5).

The first scale-1 generation must be COVERAGE-HEAVY and PREDICTOR-LIGHT: the small scale
has to EXPLORE, not inherit the 57M predictor's biases. This module labels every
generated candidate with a `candidate_source` -- one of:

    random             -- a plain constrained-random draw whose (attention, ffn, norm)
                          signature was already seen in the reference (seed-0) run.
    least_seen         -- a coverage draw whose signature the reference run did NOT
                          sample (an under-explored family the pilot fills in).
    predictor_suggested-- ranked into the top slice by an INJECTED predictor (the 57M
                          tabular prior). Capped at `predictor_guided_max_frac` of the
                          set (<=30% for the pilot); OFF (0%) when no ranker is passed.

`predictor_ranker` is INJECTED (dependency inversion): the loop passes `None` for the
first pilot generation (the most conservative "don't let the 57M predictor dominate"
choice, and within the <=30% ceiling), or a `callable(candidates) -> {cid: score}` to
turn the minority predictor slice on later. This keeps the module testable with a fake
ranker and free of any heavy predictor import.

Pure + deterministic: same candidates + same policy + same seen-set -> same labels.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Any

__all__ = [
    "SOURCE_RANDOM", "SOURCE_LEAST_SEEN", "SOURCE_PREDICTOR",
    "signature", "assign_sources",
]

SOURCE_RANDOM = "random"
SOURCE_LEAST_SEEN = "least_seen"
SOURCE_PREDICTOR = "predictor_suggested"


def signature(meta: dict) -> tuple:
    """The scale-comparable architecture signature: the (attention, ffn, norm) TYPE
    sequences. Type sequences are dimensionless, so a signature is comparable between
    the dim448 reference run and a dim192 pilot candidate."""
    return (tuple(meta.get("attention_sequence", ())),
            tuple(meta.get("ffn_kind_sequence", ())),
            tuple(meta.get("norm_sequence", ())))


def assign_sources(
    candidates: Sequence[Any], *, policy,
    seen_signatures: Iterable[tuple] | None = None,
    predictor_ranker: Callable[[Sequence[Any]], dict[str, float]] | None = None,
) -> dict[str, str]:
    """Return `{candidate_id: candidate_source}` honoring the mix policy.

    `candidates` is a sequence of objects with `.candidate_id` and `.metadata`
    (`random_legos.GeneratedCandidate`). `policy` is a `CandidateMixPolicy`
    (`predictor_guided_max_frac`, `random_least_seen_min_frac`). `seen_signatures`
    is the reference run's signature multiset (used only to split coverage into
    `random` vs `least_seen`). `predictor_ranker`, when given, scores candidates so
    the top `floor(predictor_guided_max_frac * n)` become `predictor_suggested`; the
    remaining >= `random_least_seen_min_frac` are coverage. The predictor slice is a
    HARD CEILING, never a floor.
    """
    n = len(candidates)
    if n == 0:
        return {}

    predictor_ids: set[str] = set()
    max_frac = float(getattr(policy, "predictor_guided_max_frac", 0.0) or 0.0)
    if predictor_ranker is not None and max_frac > 0.0:
        n_pred = int(max_frac * n)   # floor -> a strict <= ceiling
        if n_pred > 0:
            scores = predictor_ranker(candidates)
            ranked = sorted(
                candidates,
                key=lambda c: (float(scores.get(c.candidate_id, float("-inf"))),
                               c.candidate_id),
                reverse=True)
            predictor_ids = {c.candidate_id for c in ranked[:n_pred]}

    seen = Counter(seen_signatures or [])
    out: dict[str, str] = {}
    for c in candidates:
        if c.candidate_id in predictor_ids:
            out[c.candidate_id] = SOURCE_PREDICTOR
        elif seen.get(signature(c.metadata), 0) == 0:
            out[c.candidate_id] = SOURCE_LEAST_SEEN
        else:
            out[c.candidate_id] = SOURCE_RANDOM
    return out
