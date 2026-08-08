"""Compare protocol section A and B rankings (protocol decision section).

Spearman rank correlation on the 7 ports between:

  * the search-side logistic-regression coefficient ``beta(port_p)`` (per-port
    effect, signed);
  * the oracle-side marginal CE gain ``gain(p) = CE(baseline) - CE(baseline +
    prior[p])`` (positive = unique linearly-readable info in prior[p]).

Permutation null: randomly permute port LABELS 10 000 times, recompute rho
each time, and report the two-sided p-value as
``(count(|rho_null| >= |rho_obs|) + 1) / (n_shuffles + 1)`` (Phipson & Smyth,
2010 -- unbiased even for small N).

Inputs:
  results/search_ranking.json
  results/oracle_ranking.json

Outputs:
  results/comparison.json (printed table included as a sanity aid)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "results"
SEARCH_PATH = RESULTS_DIR / "search_ranking.json"
ORACLE_PATH = RESULTS_DIR / "oracle_ranking.json"
OUT_PATH = RESULTS_DIR / "comparison.json"

N_SHUFFLES = 10_000
RNG_SEED = 20260728


def _load_or_die(path: Path, label: str) -> dict:
    if not path.exists():
        sys.stderr.write(f"missing {label}: {path} -- run the corresponding script first.\n")
        sys.exit(2)
    return json.loads(path.read_text())


def _search_ranking(search: dict) -> dict[int, float]:
    """Return ``{port: beta}`` from the logistic-regression coefficients.

    The protocol says "per-port coefficients with standard errors" -- we use
    the coefficient (signed effect on the log-odds of tier>=1) as the SEARCH
    ranking statistic, which is exactly the de-confounded "how much does
    using this port help" quantity.  A positive coefficient => search prefers
    port p; ordering by beta_coefficient gives the SEARCH ranking.

    Fallback: if the regression failed silently, fall back to the raw
    promotion rate. This shouldn't happen (the IRLS always converges on
    well-conditioned data) but is documented in the output for transparency.
    """
    coefficients = search["logistic_regression"]["coefficients"]
    out: dict[int, float] = {}
    for p in range(7):
        key = f"port_{p}"
        if key not in coefficients:
            raise KeyError(f"missing regression coefficient for {key}")
        out[p] = float(coefficients[key]["beta"])
    return out


def _oracle_ranking(oracle: dict, variant: str) -> dict[int, float]:
    """Return ``{port: gain}`` from the oracle-side CE measurements."""
    return {
        int(p): float(oracle["variants"][variant]["per_port"][str(p)]["gain_vs_baseline_test"])
        for p in range(7)
    }


def _spearman_perm_pvalue(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_shuffles: int,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray]:
    """Two-sided permutation p-value for Spearman correlation on paired (a, b).

    Shuffle ``b`` (port labels) n_shuffles times, recompute Spearman each time,
    and count how many |rho_null| >= |rho_obs|. Returns (rho_obs, p_value).

    Phipson-Smyth (2010) correction ``(+1 / n+1)`` is applied so even ties
    don't under-report p.
    """
    rho_obs = float(stats.spearmanr(a, b).statistic)
    abs_obs = abs(rho_obs)
    count = 0
    null_distribution = np.empty(n_shuffles, dtype=np.float64)
    for i in range(n_shuffles):
        b_perm = rng.permutation(b)
        rho_null = float(stats.spearmanr(a, b_perm).statistic)
        null_distribution[i] = rho_null
        if abs(rho_null) >= abs_obs:
            count += 1
    p = (count + 1) / (n_shuffles + 1)
    return rho_obs, p, null_distribution


def main() -> int:
    search = _load_or_die(SEARCH_PATH, "search_ranking.json")
    oracle = _load_or_die(ORACLE_PATH, "oracle_ranking.json")
    rng = np.random.default_rng(RNG_SEED)

    search_ranking = _search_ranking(search)
    oracle_ranking_cum = _oracle_ranking(oracle, "cumulative")
    oracle_ranking_diff = _oracle_ranking(oracle, "differenced")

    ports = list(range(7))
    a = np.asarray([search_ranking[p] for p in ports], dtype=np.float64)
    b_cum = np.asarray([oracle_ranking_cum[p] for p in ports], dtype=np.float64)
    b_diff = np.asarray([oracle_ranking_diff[p] for p in ports], dtype=np.float64)

    rho_cum, p_cum, null_cum = _spearman_perm_pvalue(a, b_cum, n_shuffles=N_SHUFFLES, rng=rng)
    rho_diff, p_diff, null_diff = _spearman_perm_pvalue(a, b_diff, n_shuffles=N_SHUFFLES, rng=rng)

    null_cum_summary = {
        "mean": float(null_cum.mean()),
        "std": float(null_cum.std()),
        "min": float(null_cum.min()),
        "max": float(null_cum.max()),
        "abs_q95": float(np.quantile(np.abs(null_cum), 0.95)),
    }
    null_diff_summary = {
        "mean": float(null_diff.mean()),
        "std": float(null_diff.std()),
        "min": float(null_diff.min()),
        "max": float(null_diff.max()),
        "abs_q95": float(np.quantile(np.abs(null_diff), 0.95)),
    }

    out: dict = {
        "search_ranking": {"port_to_beta": {str(p): search_ranking[p] for p in ports}},
        "oracle_ranking": {
            "cumulative": {str(p): oracle_ranking_cum[p] for p in ports},
            "differenced": {str(p): oracle_ranking_diff[p] for p in ports},
        },
        "spearman_correlation": {
            "search_vs_oracle_cumulative": {
                "rho": float(rho_cum),
                "permutation_p_two_sided": float(p_cum),
                "n_shuffles": int(N_SHUFFLES),
                "null_distribution_summary": null_cum_summary,
            },
            "search_vs_oracle_differenced": {
                "rho": float(rho_diff),
                "permutation_p_two_sided": float(p_diff),
                "n_shuffles": int(N_SHUFFLES),
                "null_distribution_summary": null_diff_summary,
            },
        },
        "per_port_table": [],
        "decision_logic": (
            "rho significantly POSITIVE -> search listens to base; "
            "rho approx 0 -> search ignores base-suggested information; "
            "rho significantly NEGATIVE -> search systematically prefers the "
            "wrong ports."
        ),
        "notes": (
            "Permutation p-value uses Phipson-Smyth (+1/(n+1)) so even tied "
            "rho values don't bias the test. Two-sided: counts both extremes."
        ),
    }

    for p in ports:
        out["per_port_table"].append({
            "port": p,
            "search_beta": search_ranking[p],
            "oracle_gain_cumulative": oracle_ranking_cum[p],
            "oracle_gain_differenced": oracle_ranking_diff[p],
            "search_rank_by_beta": int(np.argsort(np.argsort([-search_ranking[q] for q in ports]))[p] + 1),
            "oracle_cumulative_rank_by_gain": int(np.argsort(np.argsort([-oracle_ranking_cum[q] for q in ports]))[p] + 1),
            "oracle_differenced_rank_by_gain": int(np.argsort(np.argsort([-oracle_ranking_diff[q] for q in ports]))[p] + 1),
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists():
        sys.stderr.write(f"refusing to overwrite existing {OUT_PATH}\n")
        return 3
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print(f"wrote {OUT_PATH}")

    # ---- human-readable table ----
    print()
    print("=" * 92)
    print(
        "Per-port ranking table (rows = port; search beta = logistic regression "
        "coefficient on tier>=1)"
    )
    print("-" * 92)
    print(
        f"{'port':>4} | {'beta(search)':>13} | {'gain(cum)':>11} | "
        f"{'gain(diff)':>11} | {'rank_s':>6} | {'rank_c':>6} | {'rank_d':>6}"
    )
    for row in out["per_port_table"]:
        print(
            f"{row['port']:>4} | {row['search_beta']:>+13.6f} | "
            f"{row['oracle_gain_cumulative']:>+11.6f} | "
            f"{row['oracle_gain_differenced']:>+11.6f} | "
            f"{row['search_rank_by_beta']:>6} | "
            f"{row['oracle_cumulative_rank_by_gain']:>6} | "
            f"{row['oracle_differenced_rank_by_gain']:>6}"
        )
    print("-" * 92)
    print(
        f"Spearman rho (search vs cumulative oracle)  = "
        f"{rho_cum:+.4f}  perm p = {p_cum:.4g}"
    )
    print(
        f"Spearman rho (search vs differenced oracle) = "
        f"{rho_diff:+.4f}  perm p = {p_diff:.4g}"
    )
    print(
        f"Null distribution (cumulative): mean {null_cum_summary['mean']:+.4f}, "
        f"std {null_cum_summary['std']:.4f}, "
        f"|rho| q95 {null_cum_summary['abs_q95']:.4f}"
    )
    print(
        f"Null distribution (differenced): mean {null_diff_summary['mean']:+.4f}, "
        f"std {null_diff_summary['std']:.4f}, "
        f"|rho| q95 {null_diff_summary['abs_q95']:.4f}"
    )
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
