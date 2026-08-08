"""Is the collected campaign data enough to train the growth predictor?

Read-only analysis of data already on disk. No training, no engine changes.

The question is NOT "do we have enough rows" -- 471 labelled candidates with
326 in the train split is plenty for a depth-3 boosted tree. The question is
whether the LABEL carries anything a model could learn beyond lego size.

Labels come from `probe_campaign_20260717/paired_outcomes/dataset.jsonl`:
each row is a paired run of the SAME base, 1000 steps, treatment = base+lego
(island trained) vs control = `continued_base` (base trained further), and
`utility_quality_delta = control_val_loss - treatment_val_loss`.

Design flaw this analysis exposes: treatment and control are neither
parameter- nor compute-matched, so "more trainable params" mechanically buys
more of the target. Everything below quantifies how much of the label that
accounts for.

The holdout split (75 rows) is never opened; fits are train -> calibration.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import xgboost as xgb

REPO = Path(__file__).resolve().parents[3].parent
SUR = REPO / "experiments" / "growth_surrogate" / "2026-07-06-probe-discrimination"
CAMPAIGN = SUR / "results" / "scale_1" / "probe_campaign_20260717"
OUT = Path(__file__).resolve().parent.parent / "results" / "feasibility.json"

# genome fields -- known before any probe runs, so a model using only these
# is "guess from the blueprint" and costs nothing to evaluate
GENOME_FEATURES = (
    "depth", "tpc", "lego_param_frac", "n_ports", "port_mean", "port_max",
    "n_softmax", "n_gdn", "n_mamba2", "n_sliding", "n_identity", "ffn_mult_mean",
)
XGB_PARAMS = dict(
    max_depth=3, eta=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
    objective="reg:squarederror", seed=0, nthread=4,
)
N_ROUNDS = 300
N_PERMUTATIONS = 200


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_matrix() -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, list[dict]]:
    pairs = _read_jsonl(CAMPAIGN / "paired_outcomes" / "dataset.jsonl")
    probe_rows: list[dict] = []
    for source in (CAMPAIGN / "dataset.jsonl",
                   SUR / "results" / "scale_1" / "dataset.jsonl"):
        probe_rows += _read_jsonl(source)
    by_candidate = {r["candidate_id"]: r for r in probe_rows if r.get("N") == 50}

    names: list[str] | None = None
    rows, targets, splits = [], [], []
    for pair in pairs:
        probe = by_candidate.get(pair["candidate_id"])
        if probe is None:
            raise SystemExit(f"no N=50 probe row for {pair['candidate_id']}")
        feat: dict[str, float] = {}

        def flatten(d: dict, prefix: str = "") -> None:
            for key, value in d.items():
                if isinstance(value, dict):
                    flatten(value, prefix + key + ".")
                elif isinstance(value, bool):
                    feat[prefix + key] = float(value)
                elif isinstance(value, (int, float)) and math.isfinite(value):
                    feat[prefix + key] = float(value)

        flatten(probe["features"])
        genome, meta = probe["candidate_genome"], probe["generator_metadata"]
        feat["depth"] = float(genome["depth"])
        feat["tpc"] = float(genome["trainable_param_count"])
        feat["lego_param_frac"] = float(genome["lego_param_frac"])
        feat["n_ports"] = float(len(genome["hyper_ports"]))
        feat["port_mean"] = float(np.mean(genome["hyper_ports"]))
        feat["port_max"] = float(max(genome["hyper_ports"]))
        for kind in ("softmax", "gdn", "mamba2", "sliding", "identity"):
            feat["n_" + kind] = float(sum(1 for a in meta["attention_sequence"] if a == kind))
        feat["ffn_mult_mean"] = float(np.mean(meta["ffn_hidden_mult_sequence"]))

        if names is None:
            names = sorted(feat)
        rows.append([feat.get(k, np.nan) for k in names])
        targets.append(pair["outcome"]["utility_quality_delta"])
        splits.append(pair["split"])

    X = np.asarray(rows)
    train = np.asarray(splits) == "train"
    X = np.where(np.isfinite(X), X, np.nanmedian(np.where(np.isfinite(X), X, np.nan)[train], axis=0))
    live = [i for i in range(X.shape[1]) if np.std(X[train, i]) > 0]
    return X[:, live], np.asarray(targets), [names[i] for i in live], np.asarray(splits), pairs


def fit_rank(X, y, cols, train, evaluate) -> tuple[float, float]:
    dtrain = xgb.DMatrix(X[train][:, cols], label=y[train])
    booster = xgb.train(XGB_PARAMS, dtrain, num_boost_round=N_ROUNDS)
    pred = booster.predict(xgb.DMatrix(X[evaluate][:, cols]))
    true = y[evaluate]
    r2 = 1.0 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum()
    return float(r2), spearman(pred, true)


def main() -> int:
    X, y, names, splits, pairs = build_matrix()
    train, calib = splits == "train", splits == "calibration"
    probe_cols = [i for i, n in enumerate(names) if n not in GENOME_FEATURES]
    genome_cols = [i for i, n in enumerate(names) if n in GENOME_FEATURES]
    tpc, depth = names.index("tpc"), names.index("depth")
    report: dict = {
        "scope": "scale_1 ONLY -- scale_5 has zero paired outcomes on disk",
        "n_labelled": len(y), "n_train": int(train.sum()),
        "n_calibration": int(calib.sum()),
        "n_holdout_sealed": int((splits == "holdout").sum()),
    }

    # -- label shape and how much of its spread is measurement noise
    sem = np.asarray([np.std(p["outcome"]["per_batch_deltas"], ddof=1)
                      / math.sqrt(len(p["outcome"]["per_batch_deltas"])) for p in pairs])
    bulk = y < 0.02
    report["label"] = {
        "all_positive": bool((y > 0).all()),
        "all_ci_excludes_zero": all(p["outcome"]["ci_low"] > 0 for p in pairs),
        "percentiles": {f"p{q}": float(np.percentile(y, q)) for q in (0, 25, 50, 75, 90, 95, 100)},
        "median_measurement_sem": float(np.median(sem)),
        "bulk_n": int(bulk.sum()), "bulk_sd": float(y[bulk].std(ddof=1)),
        "bulk_reliability": float(max(0.0, (y[bulk].var(ddof=1) - (sem[bulk] ** 2).mean())
                                      / y[bulk].var(ddof=1))),
        "tail_n": int((~bulk).sum()), "tail_max": float(y.max()),
    }

    # -- can anything beat "count the parameters"?
    report["ranking_raw_target"] = {}
    for tag, cols in (("xgb_all", list(range(len(names)))), ("xgb_genome", genome_cols),
                      ("xgb_probe", probe_cols)):
        r2, rho = fit_rank(X, y, cols, train, calib)
        report["ranking_raw_target"][tag] = {"r2": r2, "spearman": rho}
    report["ranking_raw_target"]["trivial_param_count"] = {
        "spearman": spearman(X[calib][:, tpc], y[calib])}
    report["ranking_raw_target"]["trivial_depth"] = {
        "spearman": spearman(X[calib][:, depth], y[calib])}

    # -- size is the whole story? per-depth means settle it
    depths = X[:, depth].astype(int)
    report["by_depth"] = {
        int(d): {"n": int((depths == d).sum()),
                 "mean_delta": float(y[depths == d].mean()),
                 "mean_delta_per_mparam": float((y[depths == d]
                                                 / (X[depths == d, tpc] / 1e6)).mean())}
        for d in sorted(set(depths))}

    # -- THE DISCRIMINATOR: rank inside a fixed size stratum
    report["within_stratum"] = {}
    for d in sorted(set(depths)):
        s = depths == d
        tr, ca = s & train, s & calib
        if ca.sum() < 8:
            report["within_stratum"][int(d)] = {"skipped": f"calibration n={int(ca.sum())}"}
            continue
        _, rho = fit_rank(X, y, probe_cols, tr, ca)
        report["within_stratum"][int(d)] = {
            "n_train": int(tr.sum()), "n_calibration": int(ca.sum()),
            "sd_y": float(y[s].std(ddof=1)),
            "median_sem": float(np.median(sem[s])),
            "probe_spearman": rho,
            "param_count_spearman": spearman(X[ca][:, tpc], y[ca]),
        }

    # pooled: z-score the target inside each stratum so size cannot be used at all
    yz = np.zeros_like(y)
    for d in set(depths):
        s = depths == d
        yz[s] = (y[s] - y[s].mean()) / y[s].std(ddof=1)
    r2, rho = fit_rank(X, yz, probe_cols, train, calib)
    rng = np.random.default_rng(0)
    null = []
    for _ in range(N_PERMUTATIONS):
        shuffled = yz.copy()
        shuffled[train] = rng.permutation(shuffled[train])
        null.append(fit_rank(X, shuffled, probe_cols, train, calib)[1])
    null = np.asarray(null)
    report["pooled_size_removed"] = {
        "probe_r2": r2, "probe_spearman": rho,
        "permutation_null_mean": float(null.mean()), "permutation_null_sd": float(null.std()),
        "p_value": float((np.abs(null) >= abs(rho)).mean()),
    }

    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
