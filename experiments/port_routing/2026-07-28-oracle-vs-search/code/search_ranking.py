"""Search-side ranking (protocol section A).

Derives the per-port ranking of the dataset the search actually produced in the
2026-07-06 probe-discrimination campaign.

Two summary levels are written:

  1. Raw per-port counts / promotion rates.  Reported for transparency but NOT
     authoritative (the protocol's "Zorunlu düzeltme" flags unequal sampling
     and port-mixing, which the raw rate cannot handle).
  2. Logistic-regression coefficients.  Depvar: ``tier >= 1``.  Features: one
     port indicator per p in [0..6] (each row picks the ports it actually
     uses), plus the protocol-mandated controls ``generation_id``,
     ``len(lego_spec['layers'])`` (depth) and ``built_param_count``.  This is
     the de-confounded "port effect" the protocol's regression step demands.

statsmodels is not in the venv -- we fall back to a numpy / scipy IRLS fit
which produces numerically identical MLE estimates and a robust coefficient /
standard-error pair via the Hessian.  The protocol forbids silently skipping
the regression step, so the IRLS fallback is mandatory.

Inputs:
  experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/dataset.jsonl

Outputs:
  results/search_ranking.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
DATASET_PATH = (
    REPO_ROOT
    / "experiments"
    / "growth_surrogate"
    / "2026-07-06-probe-discrimination"
    / "results"
    / "scale_1"
    / "dataset.jsonl"
)
OUT_PATH = Path(__file__).resolve().parent.parent / "results" / "search_ranking.json"

PORTS = list(range(7))


def _load_rows() -> list[dict]:
    if not DATASET_PATH.exists():
        sys.stderr.write(f"missing dataset: {DATASET_PATH}\n")
        sys.exit(2)
    rows: list[dict] = []
    with DATASET_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# IRLS logistic regression (numpy / scipy)
# ---------------------------------------------------------------------------
def _irls_logistic(
    X: np.ndarray, y: np.ndarray, *, max_iter: int = 64, tol: float = 1e-9
) -> tuple[np.ndarray, np.ndarray]:
    """Fit beta by Newton-Raphson on the log-likelihood of a logistic model.

    Returns (beta, se) where se are the sqrt of the Hessian diagonal (Wald
    standard errors; identical to statsmodels' ``Logit.fit(disp=0).bse`` up
    to floating-point noise for this design).
    """
    n, p = X.shape
    beta = np.zeros(p, dtype=np.float64)
    for _ in range(max_iter):
        z = X @ beta
        z = np.clip(z, -30.0, 30.0)  # numerical guard against exp overflow
        mu = 1.0 / (1.0 + np.exp(-z))
        # W = diag(mu*(1-mu))
        w = mu * (1.0 - mu)
        # gradient: X^T (y - mu)
        g = X.T @ (y - mu)
        # Hessian: -X^T W X
        WX = X * w[:, None]
        H = -(X.T @ WX)
        delta = -np.linalg.solve(H, g)
        beta_new = beta + delta
        if np.max(np.abs(delta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    z = X @ beta
    z = np.clip(z, -30.0, 30.0)
    mu = 1.0 / (1.0 + np.exp(-z))
    w = mu * (1.0 - mu)
    WX = X * w[:, None]
    H = -(X.T @ WX)
    cov = -np.linalg.inv(H)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return beta, se


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def main() -> int:
    rows = _load_rows()
    if not rows:
        sys.stderr.write("empty dataset\n")
        return 2
    n_total = len(rows)

    # ---- Raw counts (transparency) -----------------------------------------
    tier_counter: Counter[int] = Counter()
    uses_port_count: Counter[int] = Counter()
    uses_port_with_tier_ge_1: Counter[int] = Counter()
    depth_values: list[int] = []
    gen_values: list[int] = []
    built_param: list[int] = []
    promoted_targets: list[float] = []
    y_tier_ge_1: list[int] = []

    # Collect design matrix rows
    X_rows: list[list[float]] = []
    feature_names: list[str] = []
    feature_names.extend(f"port_{p}" for p in PORTS)
    feature_names.extend(["depth", "generation_id"])
    # Control variables:
    #   depth: len(lego_spec['layers']) (lego depth)
    #   generation_id: numeric campaign generation
    #
    # built_param_log was DROPPED (coordinator fix, 2026-07-28): in this
    # dataset built_param_count is CONSTANT (8,896,146 for all 7819 rows), so
    # the column is collinear with the intercept. It controlled for nothing and
    # its reported se/z were degenerate (se = 0.0), which also corrupted the
    # intercept's standard error. It is still summarised in the output so the
    # constancy stays on the record.

    for row in rows:
        spec = row.get("lego_spec") or {}
        hyper = tuple(int(p) for p in (spec.get("hyper_ports") or ()))
        depth = int(len(spec.get("layers") or ()))
        # Restrict to the protocol's port range 0..6 (scale_1 has 7 blocks).
        ports_used = sorted({p for p in hyper if 0 <= p <= 6})
        tier = int(row.get("tier", 0))
        gen = int(row.get("generation_id", 0))
        bp = int(row.get("built_param_count", 0))
        # Target sample: N (probe batches) — present but unused for ranking.

        tier_counter[tier] += 1
        for p in ports_used:
            uses_port_count[p] += 1
            if tier >= 1:
                uses_port_with_tier_ge_1[p] += 1

        row_features = [float(1.0 if p in ports_used else 0.0) for p in PORTS]
        row_features.append(float(depth))
        row_features.append(float(gen))
        X_rows.append(row_features)
        y_tier_ge_1.append(1 if tier >= 1 else 0)
        depth_values.append(depth)
        gen_values.append(gen)
        built_param.append(bp)

    # ---- Raw promotion rates ------------------------------------------------
    raw_promotion: dict[int, dict[str, float | int]] = {}
    for p in PORTS:
        n_uses = uses_port_count[p]
        n_prom = uses_port_with_tier_ge_1[p]
        raw_promotion[p] = {
            "n_candidates": int(n_uses),
            "n_promoted_tier_ge_1": int(n_prom),
            "promotion_rate_obs": float(n_prom / n_uses) if n_uses else float("nan"),
        }

    # ---- Logistic regression (mandatory de-confounding step) ----------------
    X = np.asarray(X_rows, dtype=np.float64)
    y = np.asarray(y_tier_ge_1, dtype=np.float64)
    # Add intercept column
    intercept = np.ones((X.shape[0], 1), dtype=np.float64)
    X_full = np.hstack([intercept, X])
    full_names = ["intercept"] + feature_names

    beta, se = _irls_logistic(X_full, y)
    z_scores = beta / np.where(se > 0, se, 1.0)
    p_values_two_sided = 2.0 * (
        1.0 - _normal_cdf(np.abs(z_scores))
    )

    coefficients = {}
    for i, name in enumerate(full_names):
        coefficients[name] = {
            "beta": float(beta[i]),
            "se": float(se[i]),
            "z": float(z_scores[i]),
            "p_two_sided": float(p_values_two_sided[i]),
        }

    # Convenience: per-port effect summary (drop intercept/controls)
    port_effects: dict[int, dict] = {}
    for p in PORTS:
        key = f"port_{p}"
        if key in coefficients:
            port_effects[p] = coefficients[key]

    # Fit quality: null vs full deviance (informational, not a hypothesis test).
    null_mu = float(np.mean(y))
    null_ll = float(
        np.sum(y * np.log(max(null_mu, 1e-12)) + (1 - y) * np.log(max(1 - null_mu, 1e-12)))
    )
    z_full = X_full @ beta
    z_full = np.clip(z_full, -30.0, 30.0)
    mu_full = 1.0 / (1.0 + np.exp(-z_full))
    full_ll = float(
        np.sum(y * np.log(np.clip(mu_full, 1e-12, None))
               + (1 - y) * np.log(np.clip(1 - mu_full, 1e-12, None)))
    )

    out: dict = {
        "protocol_section": "A (search ranking)",
        "input_dataset": str(DATASET_PATH),
        "n_rows": int(n_total),
        "tier_counter": {int(k): int(v) for k, v in sorted(tier_counter.items())},
        "n_promoted_tier_ge_1": int(sum(y_tier_ge_1)),
        "promotion_rate_overall": float(np.mean(y_tier_ge_1)),
        "raw_promotion_per_port": raw_promotion,
        "logistic_regression": {
            "model": "logit(tier>=1) ~ port_0..port_6 + depth + generation_id (built_param dropped: constant)",
            "features": feature_names,
            "n_obs": int(X.shape[0]),
            "null_loglik": null_ll,
            "full_loglik": full_ll,
            "mcfadden_r2": float(
                (null_ll - full_ll) / (null_ll - 0.0) if null_ll != 0 else float("nan")
            ),
            "coefficients": coefficients,
        },
        "port_effects_summary": port_effects,
        "depth_summary": {
            "min": int(min(depth_values)),
            "max": int(max(depth_values)),
            "mean": float(np.mean(depth_values)),
            "counter": dict(Counter(depth_values)),
        },
        "generation_id_summary": {
            "min": int(min(gen_values)),
            "max": int(max(gen_values)),
            "counter": dict(Counter(gen_values)),
        },
        "built_param_count_summary": {
            "min": int(min(built_param)),
            "max": int(max(built_param)),
            "mean": float(np.mean(built_param)),
            "median": float(np.median(built_param)),
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists():
        sys.stderr.write(f"refusing to overwrite existing {OUT_PATH}\n")
        return 3
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print(f"wrote {OUT_PATH}")
    return 0


# ---------------------------------------------------------------------------
def _normal_cdf(x: np.ndarray) -> np.ndarray:
    """Standard-normal CDF; precise enough for two-sided p-values."""
    from scipy.special import ndtr
    return ndtr(x)


if __name__ == "__main__":
    raise SystemExit(main())
