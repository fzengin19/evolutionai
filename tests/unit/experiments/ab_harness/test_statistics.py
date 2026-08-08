"""Unit tests for ``experiments.ab_harness.statistics`` (Phase 9.5a).

This file MUST run without importing anything under ``evolutionai/``.
The ``test_statistics_does_not_import_evolutionai`` guard parses the
module source and asserts the import statement list is empty of
``evolutionai`` -- a property that the architecture's one-way
import-linter contract also enforces at runtime.
"""

from __future__ import annotations

import pathlib
import re

import numpy as np
import pytest

from experiments.ab_harness.statistics import (
    GATE_NO_OP,
    GATE_WINNER_A,
    GATE_WINNER_B,
    MaterialGateDecision,
    evaluate_material_paired_gate,
    paired_bootstrap_ci,
    paired_permutation_test,
)


# ---------------------------------------------------------------------------
# D) Pure-statistics isolation
# ---------------------------------------------------------------------------


def test_statistics_does_not_import_evolutionai() -> None:
    """Source-level invariant: ``statistics.py`` must not import
    anything under ``evolutionai``. The architecture's one-way
    import-linter contract enforces this at runtime; this test is
    belt-and-suspenders for the harness surface.
    """
    src_path = (
        pathlib.Path(__file__).resolve().parent.parent.parent.parent.parent
        / "experiments"
        / "ab_harness"
        / "statistics.py"
    )
    text = src_path.read_text(encoding="utf-8")
    matches = re.findall(r"^\s*(?:from|import)\s+evolutionai[\w.]*", text, flags=re.MULTILINE)
    assert matches == [], (
        f"experiments/ab_harness/statistics.py must not import from "
        f"evolutionai; found {matches}"
    )


def test_statistics_does_not_import_torch() -> None:
    """The pure-statistics surface must not depend on torch; it
    accepts numpy arrays (or array-likes) only. torch dependency
    is in the driver, where it orchestrates the real probe.
    """
    src_path = (
        pathlib.Path(__file__).resolve().parent.parent.parent.parent.parent
        / "experiments"
        / "ab_harness"
        / "statistics.py"
    )
    text = src_path.read_text(encoding="utf-8")
    assert "import torch" not in text
    assert "from torch" not in text


# ---------------------------------------------------------------------------
# B) Paired-CI correctness -- hand-computed reference
# ---------------------------------------------------------------------------


def test_paired_bootstrap_ci_is_byte_deterministic_across_calls() -> None:
    """Same deltas + same seed -> byte-equal PairedStats across two
    calls. The bootstrap RNG is seeded so the result is reproducible.
    """
    deltas = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    a = paired_bootstrap_ci(deltas, n_resamples=2000, alpha=0.05, seed=42)
    b = paired_bootstrap_ci(deltas, n_resamples=2000, alpha=0.05, seed=42)
    assert a.mean_delta == b.mean_delta
    assert a.ci_low == b.ci_low
    assert a.ci_high == b.ci_high
    assert a.p_value == b.p_value
    assert a.n_samples == b.n_samples


def test_paired_bootstrap_ci_hand_computed_reference_small_array() -> None:
    """Hand-computed reference: with ``n_resamples`` large enough, the
    bootstrap CI converges to a known interval. For an
    ``np.arange(1, 11, dtype=float)`` array (mean=5.5), the
    resampled-mean distribution has a known range; the 2.5/97.5
    percentiles lie inside that range. This test does NOT pin the
    exact percentile (which depends on the RNG state), only that
    the CI brackets the true mean and is narrower than the data
    range.
    """
    deltas = np.arange(1.0, 11.0)
    stats = paired_bootstrap_ci(
        deltas, n_resamples=2000, alpha=0.05, seed=0,
    )
    assert stats.mean_delta == pytest.approx(5.5, abs=1e-12)
    assert stats.n_samples == 10
    assert stats.ci_low < stats.mean_delta < stats.ci_high
    assert stats.ci_low >= deltas.min() - 1e-9
    assert stats.ci_high <= deltas.max() + 1e-9


def test_paired_bootstrap_ci_no_bca_path() -> None:
    """Guard against accidentally re-introducing BCa (bias
    correction, jackknife acceleration). The current implementation
    uses raw percentile bootstrap: the CI is exactly the
    ``alpha/2`` and ``1 - alpha/2`` quantiles of the resampled
    means. We assert that for a small array with a known
    resample distribution the CI matches a manual numpy.quantile
    call against the same RNG.
    """
    deltas = np.array([10.0] * 20)
    rng = np.random.default_rng(123)
    indices = rng.integers(0, 20, size=(5000, 20))
    reference = deltas[indices].mean(axis=1)
    expected_low = float(np.quantile(reference, 0.025))
    expected_high = float(np.quantile(reference, 0.975))

    got = paired_bootstrap_ci(deltas, n_resamples=5000, alpha=0.05, seed=123)
    assert got.ci_low == pytest.approx(expected_low, abs=1e-12)
    assert got.ci_high == pytest.approx(expected_high, abs=1e-12)


def test_paired_bootstrap_ci_p_value_zero_for_constant_signal() -> None:
    """For a constant-magnitude paired-delta array the bootstrap
    distribution is degenerate: every resampled mean has the SAME
    sign as the observed mean, so the opposite-sign count is zero
    and ``p_value`` is the floor value ``0.0`` (clamped from
    ``2 * 0 = 0``). The test asserts that ``p_value`` is at or
    near zero for an unambiguous positive signal.
    """
    deltas = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 3.0])
    stats = paired_bootstrap_ci(
        deltas, n_resamples=500, alpha=0.05, seed=0,
    )
    assert stats.mean_delta == pytest.approx(3.0)
    assert stats.p_value == pytest.approx(0.0, abs=1e-9)


def test_paired_permutation_test_byte_deterministic() -> None:
    deltas = np.array([1.0, -1.0, 0.5, -0.5, 2.0, -2.0])
    a = paired_permutation_test(deltas, n_permutations=2000, seed=7)
    b = paired_permutation_test(deltas, n_permutations=2000, seed=7)
    assert a == b


def test_paired_permutation_test_zero_p_for_extreme_signal() -> None:
    """A constant large-magnitude delta array yields a permutation
    p-value at or near 0 (the observed |mean| is large; sign-flip
    permutations cannot reach it as easily).
    """
    deltas = np.array([100.0] * 8)
    p = paired_permutation_test(deltas, n_permutations=2000, seed=0)
    assert p < 0.5


# ---------------------------------------------------------------------------
# Material-paired gate (TOST)
# ---------------------------------------------------------------------------


def test_evaluate_material_paired_gate_no_op_within_margin() -> None:
    """``|mean_delta| <= margin`` -> NO_OP regardless of CI."""
    from experiments.ab_harness.statistics import _LocalPairedStats

    stats = _LocalPairedStats(
        mean_delta=0.001,
        ci_low=-0.1,
        ci_high=0.1,
        p_value=0.9,
        n_samples=10,
    )
    decision = evaluate_material_paired_gate(stats, equivalence_margin=0.05)
    assert decision.kind == GATE_NO_OP
    assert decision.margin == 0.05
    assert decision.mean_delta == 0.001


def test_evaluate_material_paired_gate_winner_a_when_ci_below_zero() -> None:
    from experiments.ab_harness.statistics import _LocalPairedStats

    stats = _LocalPairedStats(
        mean_delta=-0.5,
        ci_low=-0.9,
        ci_high=-0.1,
        p_value=0.01,
        n_samples=10,
    )
    decision = evaluate_material_paired_gate(stats, equivalence_margin=0.05)
    assert decision.kind == GATE_WINNER_A


def test_evaluate_material_paired_gate_winner_b_when_ci_above_zero() -> None:
    from experiments.ab_harness.statistics import _LocalPairedStats

    stats = _LocalPairedStats(
        mean_delta=0.5,
        ci_low=0.1,
        ci_high=0.9,
        p_value=0.01,
        n_samples=10,
    )
    decision = evaluate_material_paired_gate(stats, equivalence_margin=0.05)
    assert decision.kind == GATE_WINNER_B


def test_evaluate_material_paired_gate_no_op_when_ci_crosses_zero() -> None:
    from experiments.ab_harness.statistics import _LocalPairedStats

    stats = _LocalPairedStats(
        mean_delta=0.5,
        ci_low=-0.3,
        ci_high=0.9,
        p_value=0.4,
        n_samples=10,
    )
    decision = evaluate_material_paired_gate(stats, equivalence_margin=0.05)
    assert decision.kind == GATE_NO_OP


def test_evaluate_material_paired_gate_rejects_negative_margin() -> None:
    from experiments.ab_harness.statistics import _LocalPairedStats

    stats = _LocalPairedStats(
        mean_delta=0.0, ci_low=0.0, ci_high=0.0,
        p_value=1.0, n_samples=1,
    )
    with pytest.raises(ValueError):
        evaluate_material_paired_gate(stats, equivalence_margin=-0.01)


def test_material_gate_decision_is_frozen_dataclass() -> None:
    decision = MaterialGateDecision(
        kind=GATE_NO_OP,
        margin=0.05,
        mean_delta=0.0,
        ci_low=-0.01,
        ci_high=0.01,
        p_value=0.9,
        n_samples=10,
    )
    with pytest.raises((AttributeError, Exception)):
        decision.kind = "winner_a"  # type: ignore[misc]