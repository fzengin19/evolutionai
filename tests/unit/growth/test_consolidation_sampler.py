"""Unit tests for ``RoundHistoryConsolidationSampler`` (Phase 10c).

Caveat (10c-mechanical-done): these tests pin the MECHANICS:
  - ``sample(candidates=...)`` returns a non-empty list when the
    history is non-empty (no stub/empty fallback).
  - The batch size is ``max(min_samples, int(ratio * n))``
    clamped to ``len(history)``.
  - The draw is WITHOUT replacement (no duplicates within a
    single ``sample()`` call).
  - CRN-determinism: same seed + same history + same call_count
    -> same output.
  - Empty history -> empty batch.
  - Invalid ``ratio`` (< 0 or > 1) and ``min_samples < 1`` ->
    ``ValueError``.

The "is this the right consolidation policy for the plateau
ceiling" question is left to the campaign operator.
"""

from __future__ import annotations

import pytest

from evolutionai.growth.consolidation_sampler import (
    RoundHistoryConsolidationSampler,
)


def test_sample_returns_nonempty_batch_for_nonempty_history() -> None:
    """Real-batch acceptance: a non-empty history produces a
    non-empty batch (no stub/empty fallback)."""
    history = list(range(100))
    sampler = RoundHistoryConsolidationSampler(
        history=history, ratio=0.01, min_samples=2, seed=0,
    )
    batch = sampler.sample(candidates=())
    assert len(batch) >= 2, (
        f"expected at least min_samples=2 items; got {len(batch)}"
    )
    assert len(batch) >= int(0.01 * 100), (
        f"expected ratio*len(history)={int(0.01 * 100)} items"
    )


def test_sample_clamps_to_history_size_when_target_exceeds_history() -> None:
    """If ``ratio * len(history) > len(history)`` is impossible by
    construction (ratio in [0,1]); the more important clamp is
    ``target = min(target, n)`` -- a tiny history (e.g. n=1) with
    ``min_samples=5`` returns the whole history (size 1), not 5.
    """
    history = [42]
    sampler = RoundHistoryConsolidationSampler(
        history=history, ratio=1.0, min_samples=5, seed=0,
    )
    batch = sampler.sample(candidates=())
    assert len(batch) == 1
    assert batch[0] == 42


def test_sample_draws_without_replacement() -> None:
    """Within a single ``sample()`` call no history item is
    drawn twice -- the WITHOUT-replacement invariant.
    """
    history = list(range(50))
    sampler = RoundHistoryConsolidationSampler(
        history=history, ratio=1.0, min_samples=2, seed=0,
    )
    batch = sampler.sample(candidates=())
    assert len(batch) == 50
    assert len(set(batch)) == 50, (
        "sample() MUST draw without replacement -- duplicates "
        "would silently bias the mixed batch"
    )
    assert set(batch) == set(history)


def test_sample_is_crn_deterministic() -> None:
    """Same history + same seed + same call_count -> same output.
    Re-running the test surface MUST yield identical batches.
    """
    history = list(range(100))
    s1 = RoundHistoryConsolidationSampler(
        history=history, ratio=0.05, min_samples=3, seed=42,
    )
    s2 = RoundHistoryConsolidationSampler(
        history=history, ratio=0.05, min_samples=3, seed=42,
    )
    b1 = s1.sample(candidates=())
    b2 = s2.sample(candidates=())
    assert b1 == b2


def test_sample_advances_call_count_across_calls() -> None:
    """Two calls on the same sampler with the same seed yield
    DIFFERENT batches -- the call_count advances the CRN seed
    so multiple thaw events see different mixed batches.
    """
    history = list(range(100))
    sampler = RoundHistoryConsolidationSampler(
        history=history, ratio=0.5, min_samples=10, seed=0,
    )
    b1 = sampler.sample(candidates=())
    b2 = sampler.sample(candidates=())
    assert b1 != b2, (
        "two successive sample() calls on the same sampler MUST "
        "yield different batches (CRN monotonic call_count)"
    )


def test_sample_empty_history_returns_empty_batch() -> None:
    """An empty history yields an empty batch (no stub/None)."""
    sampler = RoundHistoryConsolidationSampler(
        history=[], ratio=0.01, min_samples=2, seed=0,
    )
    batch = sampler.sample(candidates=())
    assert batch == []


def test_sample_ignores_candidates_argument() -> None:
    """The ABC ``sample(candidates=...)`` arg is IGNORED -- the
    history IS the source. Passing candidates must NOT pollute
    the batch with non-history items.
    """
    history = ["a", "b", "c"]
    sampler = RoundHistoryConsolidationSampler(
        history=history, ratio=1.0, min_samples=2, seed=0,
    )
    # ``candidates`` is non-empty but irrelevant.
    batch = sampler.sample(candidates=["x", "y", "z", "w"])
    assert set(batch) == set(history)
    assert "x" not in batch and "y" not in batch


def test_validates_constructor_knobs() -> None:
    with pytest.raises(ValueError):
        RoundHistoryConsolidationSampler(history=[], ratio=-0.1)
    with pytest.raises(ValueError):
        RoundHistoryConsolidationSampler(history=[], ratio=1.5)
    with pytest.raises(ValueError):
        RoundHistoryConsolidationSampler(history=[], min_samples=0)


def test_append_history_extends_live_history() -> None:
    """The sampler holds a reference to a live history list; the
    controller appends each round's batch via ``append_history``
    so the next ``sample()`` call sees the new items.
    """
    sampler = RoundHistoryConsolidationSampler(
        history=[1, 2, 3], ratio=1.0, min_samples=2, seed=0,
    )
    assert sampler.history_size == 3
    sampler.append_history([4, 5])
    assert sampler.history_size == 5
    batch = sampler.sample(candidates=())
    assert set(batch) == {1, 2, 3, 4, 5}