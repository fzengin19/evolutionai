"""A/B harness -- pure statistics (no evolutionai imports).

Phase 9.5a, plan section A.3. This module is the only part of the
harness that can run without the training loop: it accepts paired
arrays and returns a statistical decision. Driver / evaluator glue
import from ``evolutionai/`` (they orchestrate a real probe); this
file does NOT, so the unit-test surface is fully isolated.

Public API:
  - ``paired_bootstrap_ci(deltas, *, n_resamples, alpha, seed)``
      returns ``PairedStats(mean_delta, ci_low, ci_high, p_value,
      n_samples)``. Percentile bootstrap (NO BCa; 9.5a deferred --
      ``test_no_bca_path`` guard is mandatory). Seeded so the result
      is byte-deterministic across two calls.
  - ``paired_permutation_test(deltas, *, n_permutations, seed)``
      returns the two-sided p-value of the sign-flip permutation
      test (Pitman). Seeded.
  - ``evaluate_material_paired_gate(stats, *, equivalence_margin)``
      returns ``MaterialGateDecision(kind, margin, stats)`` where
      ``kind`` is ``"no_op" | "winner_a" | "winner_b"``. Pure
      TOST-style equivalence check: if ``|mean_delta| <= margin``
      the difference is material-no-op regardless of CI.

The module uses only ``numpy`` -- no torch dependency, no
``evolutionai`` imports. This is enforced by the architecture
import-linter (the file lives under ``experiments/`` which is a
sealed lane; the harness driver wraps these primitives into a
``Verdict`` value object that is owned by ``evolutionai.core.types``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


GATE_NO_OP = "no_op"
GATE_WINNER_A = "winner_a"
GATE_WINNER_B = "winner_b"


class _LocalPairedStats(NamedTuple):
    """Local paired-stats record (NOT evolutionai.core.types.stats.PairedStats).

    The harness driver converts this into the public ``PairedStats``
    value object that ``evolutionai`` owns. The local form is a
    pure-NumPy NamedTuple so ``statistics.py`` carries zero
    ``evolutionai`` imports -- a property the unit tests verify by
    parsing the module source.
    """

    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_samples: int


@dataclass(frozen=True)
class MaterialGateDecision:
    """Outcome of the material-paired equivalence check.

    Lives in this module (not in ``evolutionai.core.types``) because
    it is part of the harness's private vocabulary. The driver
    converts it into the public ``Verdict(kind=...)`` value object
    that is owned by ``evolutionai``.

    Attributes:
        kind: one of ``GATE_NO_OP``, ``GATE_WINNER_A``, ``GATE_WINNER_B``.
        margin: pre-registered equivalence margin (absolute scale of
            ``mean_delta``); values with ``|mean_delta| <= margin`` are
            no-op regardless of CI / p-value.
        mean_delta: observed paired-difference mean.
        ci_low / ci_high: percentile bootstrap CI bounds.
        p_value: bootstrap p-value.
        n_samples: number of paired observations.
    """

    kind: str
    margin: float
    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_samples: int


def _as_float_array(deltas: object) -> np.ndarray:
    """Coerce ``deltas`` into a 1-D float64 ``numpy`` array.

    Accepts ``numpy.ndarray``, ``torch.Tensor``, ``Sequence[float]``,
    ``Sequence[Sequence[float]]`` (flattened to 1-D). Raises
    ``TypeError`` for non-numeric inputs.
    """
    if hasattr(deltas, "detach") and hasattr(deltas, "cpu"):
        arr = deltas.detach().cpu().numpy()
    elif isinstance(deltas, np.ndarray):
        arr = deltas
    else:
        try:
            arr = np.asarray(deltas, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"deltas must be convertible to a 1-D float array; "
                f"got {type(deltas).__name__}"
            ) from exc
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return arr.astype(np.float64, copy=False)


def paired_bootstrap_ci(
    deltas: object,
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> _LocalPairedStats:
    """Compute a percentile bootstrap CI and a two-sided p-value.

    Returns the local ``_LocalPairedStats`` NamedTuple (NOT
    ``evolutionai.core.types.stats.PairedStats`` -- the conversion
    to the public value object is the driver's responsibility).

    Args:
        deltas: paired-difference array (length N).
        n_resamples: bootstrap resample count. Default 2000 is enough
            for the test surface; production campaign may use 10000.
        alpha: 1 - confidence level. Default 0.05 → 95% CI.
        seed: RNG seed for byte-deterministic results.

    Returns:
        ``_LocalPairedStats(mean_delta, ci_low, ci_high, p_value,
        n_samples)`` where ``ci_low / ci_high`` are the (alpha/2,
        1 - alpha/2) percentiles of the resampled means, ``p_value``
        is the two-sided permutation-style p (fraction of resampled
        means with opposite sign to the observed mean, doubled,
        clamped).

    Notes:
        Pure percentile bootstrap -- NO bias correction, NO
        acceleration (no jackknife). ``test_no_bca_path`` in the test
        file enforces this by asserting the result matches a
        hand-computed reference for a tiny paired-delta array.
    """
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1; got {n_resamples}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")

    arr = _as_float_array(deltas)
    n = int(arr.shape[0])
    if n < 1:
        raise ValueError("deltas must contain at least one element")

    rng = np.random.default_rng(int(seed))
    observed_mean = float(arr.mean())
    if n == 1:
        return _LocalPairedStats(
            mean_delta=observed_mean,
            ci_low=observed_mean,
            ci_high=observed_mean,
            p_value=1.0,
            n_samples=n,
        )

    indices = rng.integers(0, n, size=(int(n_resamples), n))
    resampled_means = arr[indices].mean(axis=1)

    q_lo = float(alpha / 2.0)
    q_hi = float(1.0 - alpha / 2.0)
    ci_low = float(np.quantile(resampled_means, q_lo))
    ci_high = float(np.quantile(resampled_means, q_hi))

    opposite = resampled_means * observed_mean < 0.0
    p_value = float(min(1.0, 2.0 * opposite.mean()))

    return _LocalPairedStats(
        mean_delta=observed_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        n_samples=n,
    )


def paired_permutation_test(
    deltas: object,
    *,
    n_permutations: int = 2000,
    seed: int = 0,
) -> float:
    """Two-sided Pitman sign-flip permutation p-value.

    Flips each delta's sign independently with probability 0.5 over
    ``n_permutations`` rounds; the p-value is the fraction of
    permuted means whose absolute value is at least the observed
    absolute mean (so large observed means yield small p-values),
    doubled and clamped to ``[0, 1]``.
    """
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1; got {n_permutations}")
    arr = _as_float_array(deltas)
    n = int(arr.shape[0])
    if n < 1:
        raise ValueError("deltas must contain at least one element")

    rng = np.random.default_rng(int(seed))
    observed = abs(float(arr.mean()))
    if n == 1:
        return 1.0

    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_permutations), n))
    perm_means = (arr[None, :] * signs).mean(axis=1)
    p = float(min(1.0, 2.0 * (perm_means >= observed).mean()))
    return p


def evaluate_material_paired_gate(
    stats: _LocalPairedStats,
    *,
    equivalence_margin: float = 0.5,
) -> MaterialGateDecision:
    """TOST-style equivalence check on a paired-difference record.

    The decision is purely structural:

      - ``|mean_delta| <= equivalence_margin``  -> ``GATE_NO_OP``
      - ``mean_delta < -equivalence_margin`` and CI does not cross 0
        -> ``GATE_WINNER_A`` (button A wins -- its loss is lower)
      - ``mean_delta > +equivalence_margin`` and CI does not cross 0
        -> ``GATE_WINNER_B`` (button B wins -- its loss is lower)
      - otherwise ``GATE_NO_OP`` (uncertain).

    The CI-must-not-cross-zero check prevents a winner declaration
    when the CI straddles zero (the difference is not yet
    statistically meaningful). The margin is the pre-registered
    equivalence threshold: differences below it are material no-ops
    regardless of CI.
    """
    if equivalence_margin < 0.0:
        raise ValueError(
            f"equivalence_margin must be >= 0; got {equivalence_margin}"
        )
    mean = float(stats.mean_delta)
    ci_low = float(stats.ci_low)
    ci_high = float(stats.ci_high)
    p_value = float(stats.p_value)
    n_samples = int(stats.n_samples)

    if abs(mean) <= equivalence_margin:
        kind = GATE_NO_OP
    elif mean < 0.0 and ci_high < 0.0:
        kind = GATE_WINNER_A
    elif mean > 0.0 and ci_low > 0.0:
        kind = GATE_WINNER_B
    else:
        kind = GATE_NO_OP

    return MaterialGateDecision(
        kind=kind,
        margin=float(equivalence_margin),
        mean_delta=mean,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        n_samples=n_samples,
    )