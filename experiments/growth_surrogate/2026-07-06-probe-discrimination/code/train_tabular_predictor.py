"""First tabular predictor / feature diagnostic on the seed-0 growth dataset.

WHAT THIS IS. A conservative RANKING + FEATURE diagnostic, NOT a trusted commit
predictor. The dataset has 455 rows but only 40 candidates carry an N=200 label and
15 an N=400 label, so nothing here can support a direct grow/commit decision.

THE LOAD-BEARING CAVEAT (selection bias / censoring). N=50 exists for all 200
candidates, but N=200 only for the 40 the composite selector promoted and N=400
only for the 15 it promoted again. So "do N=50 features predict N=200/N=400?" is
answerable ONLY inside the selector-compressed, top-ranked survivor set -- the
dropped 160/25 have no later label. Any correlation or top-k lift here is measured
inside an already-truncated range and is OPTIMISTIC for the full population. This
is a bigger threat to the conclusion than which model class we use.

MODEL. XGBoost/sklearn are preferred but ABSENT in this env (no network install),
so the model is a numpy closed-form ridge (LOO-validated) plus scipy rank
correlations. A GBM would overfit 15-40 rows anyway; ridge + rank-corr is the
honest ceiling. The report states the fallback explicitly.

PROMOTION LABEL. `promoted_to_next_tier` is null on every row by design; the
authoritative promotion set is the manifest's promotions_per_tier -- a DETERMINISTIC
composite of the very features we would feed a promotion classifier. So "predicting
promotion" only re-derives the selector formula; it is heuristic IMITATION, not an
outcome, and is reported as such (not modelled).
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import stats

RESULTS = Path(__file__).resolve().parent.parent / "results"
DATASET = RESULTS / "autonomous_growth_dataset.jsonl"
MANIFEST = RESULTS / "autonomous_growth_manifest.json"

# The outcome the predictor tries to rank/regress (raw loss drop over the frozen
# base at the LATER tier). We also carry the cost-normalized variant for reporting.
OUTCOME = "loss_drop_vs_base_last"
OUTCOME_COST = "loss_improvement_per_mparam"

# Early-probe features taken from the SOURCE (early) tier. Deliberately few -- with
# 15-40 rows a wide feature set only invites overfitting.
EARLY_PROBE_FEATURES = [
    "loss_drop_vs_base_last", "early_slope", "late_slope",
    "improvement_acceleration", "island_grad_alive_ratio", "max_loss_spike_pct",
    # Layer-level credit assignment (schema v6). Missing on v5 rows -> NaN,
    # handled by the missing-indicator + impute step in _feature_matrix (never a
    # silent 0.0 -- 0 is a MEANINGFUL value for cv / zero_layer_count).
    "layer_grad_summary.zero_layer_count", "layer_grad_summary.max_share",
    "layer_grad_summary.cv",
]
# Architecture features (known BEFORE any probe -- the cheapest possible prior).
ARCH_FAMILIES_ATTN = ["softmax", "sparse", "mamba", "mamba2", "sigmoid",
                      "relu2", "differential"]


def _gbm_available() -> bool:
    return any(importlib.util.find_spec(m) for m in ("xgboost", "sklearn"))


# --------------------------------------------------------------------------
# Load + join
# --------------------------------------------------------------------------

def load_rows(path: Path = DATASET) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()]


def by_tier(rows: list[dict]) -> dict[int, dict[str, dict]]:
    """{tier: {candidate_id: row}} -- one row per (tier, candidate)."""
    out: dict[int, dict[str, dict]] = {}
    for r in rows:
        out.setdefault(int(r["tier"]), {})[r["candidate_id"]] = r
    return out


# The scale-10 reference base (BASE_RUN_SPEC.expected_param_count). seed-0 rows
# predate the scale block, so their island fraction is taken against this reference.
_REFERENCE_BASE_PARAMS = 57_364_307

# ABSOLUTE (same-scale-only) features: they encode raw param magnitude, which means
# opposite things at different scales (a 3M graft is huge on a 5M base, small on a 57M
# one). They MUST be dropped when a feature set pools rows from >1 scale profile.
ABSOLUTE_SAME_SCALE_FEATURES = ("param_mparam_same_scale_only",)
REFERENCE_SCALE_INDEX_DEFAULT = 10


def _scale_key(row: dict):
    """The numeric scale a row belongs to. seed-0 rows predate the scale block -> they
    are the reference regime (scale 10). Reads the new `scale` field, falling back to
    the legacy `scale_index` for any older stamped rows."""
    if row.get("scale") is not None:
        return row["scale"]
    if row.get("scale_index") is not None:
        return row["scale_index"]
    return REFERENCE_SCALE_INDEX_DEFAULT


def _arch_features(row: dict, *, cross_scale: bool = False) -> dict[str, float]:
    md = row["generator_metadata"]
    attn = md.get("attention_sequence", [])
    depth = float(md.get("depth", len(attn) or 1))
    mult = md.get("ffn_hidden_mult_sequence", []) or [4.0]
    params = float(md.get("trainable_param_count", 0))
    # RELATIVE size, not absolute Mparam: a predictor meant to transfer across scales
    # must not key on absolute param count (a 3M graft is huge on a 5M base, small on
    # a 57M one). lego_param_frac = island params / base params is scale-invariant.
    # Prefer the sample's own stamped base; seed-0 rows predate it (all scale-10) so
    # they fall back to the scale-10 reference.
    base = float(row.get("built_param_count") or row.get("base_param_count_observed")
                 or _REFERENCE_BASE_PARAMS)
    feats = {
        "depth": depth,
        "lego_param_frac": params / base if base else 0.0,
    }
    # Absolute Mparam is a same-scale-only diagnostic: keep it ONLY when every row in
    # the feature set is the SAME scale; DROP it (programmatically) when scales are
    # pooled, so a cross-scale predictor never keys on absolute magnitude. Inserted in
    # its original column position (right after lego_param_frac) so a single-scale run
    # keeps a byte-stable feature order.
    if not cross_scale:
        feats["param_mparam_same_scale_only"] = params / 1e6
    feats["ffn_mult_mean"] = float(mean(mult))
    feats["n_hyper_ports"] = float(len(md.get("hyper_ports", [])))
    for fam in ARCH_FAMILIES_ATTN:
        feats[f"has_{fam}"] = float(fam in attn)
    return feats


def _get_nested(d: dict, dotted: str):
    """Read a possibly-nested feature by dotted path ('layer_grad_summary.cv')."""
    cur: object = d
    for part in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def _probe_features(row: dict, prefix: str) -> dict[str, float]:
    f = row.get("features") or {}
    out = {}
    for k in EARLY_PROBE_FEATURES:
        v = _get_nested(f, k)
        # Missing stays NaN (mixed v5/v6 datasets): _feature_matrix turns it into
        # a __missing indicator + imputed value; a fake 0.0 would conflate
        # "absent" with a real zero.
        out[f"{prefix}_{k}"] = float(v) if v is not None else float("nan")
    return out


def _outcome(row: dict, key: str) -> float:
    v = (row.get("features") or {}).get(key)
    return float(v) if v is not None else float("nan")


# --------------------------------------------------------------------------
# Numpy ridge with leave-one-out validation
# --------------------------------------------------------------------------

def _standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)   # constant columns -> no scaling
    return (x - mu) / sd, mu, sd


def _ridge_fit(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Closed-form ridge on centered/standardized X; returns (weights, intercept)."""
    n, d = x.shape
    xc, _, _ = _standardize(x)
    yb = y.mean()
    yc = y - yb
    a = xc.T @ xc + lam * np.eye(d)
    w = np.linalg.solve(a, xc.T @ yc)
    return w, yb


def loo_ridge(x: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Leave-one-out ridge predictions (each point predicted from the other n-1)."""
    n = x.shape[0]
    preds = np.empty(n)
    for i in range(n):
        mask = np.arange(n) != i
        xt, yt = x[mask], y[mask]
        mu, sd = xt.mean(axis=0), xt.std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        xt_s = (xt - mu) / sd
        yb = yt.mean()
        a = xt_s.T @ xt_s + lam * np.eye(x.shape[1])
        w = np.linalg.solve(a, xt_s.T @ (yt - yb))
        xi_s = (x[i] - mu) / sd
        preds[i] = xi_s @ w + yb
    return preds


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def _spearman(a, b) -> tuple[float, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        return float("nan"), float("nan")   # constant input -> correlation undefined
    r = stats.spearmanr(a, b)
    return float(r.statistic), float(r.pvalue)


def _kendall(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        return float("nan")
    return float(stats.kendalltau(a, b).statistic)


def _topk_lift(y_pred, y_true, k: int) -> dict:
    """Rank by predicted; measure top-k mean actual vs overall mean, and how many of
    the TRUE top-k the predicted top-k recovers vs the random expectation k/M."""
    n = len(y_true)
    order = np.argsort(-y_pred)
    top = order[:k]
    true_top = set(np.argsort(-y_true)[:k].tolist())
    recovered = len(set(top.tolist()) & true_top)
    return {
        "k": k, "n": n,
        "topk_mean_actual": float(np.mean(y_true[top])),
        "overall_mean_actual": float(np.mean(y_true)),
        "lift_over_mean": float(np.mean(y_true[top]) - np.mean(y_true)),
        "topk_recall": recovered / k,
        "random_recall_expect": k / n,
    }


def _bootstrap_spearman_ci(y_pred, y_true, n_boot=2000, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stat = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yp, yt = y_pred[idx], y_true[idx]
        if len(set(idx.tolist())) < 3 or np.ptp(yp) < 1e-12 or np.ptp(yt) < 1e-12:
            continue
        r = stats.spearmanr(yp, yt).statistic
        if not math.isnan(r):
            stat.append(r)
    if not stat:
        return float("nan"), float("nan")
    lo, hi = np.percentile(stat, [2.5, 97.5])
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# One transfer task (early tier features -> late tier outcome)
# --------------------------------------------------------------------------

def _feature_matrix(cands: list[str], src: dict[str, dict], feature_set: str,
                    *, cross_scale: bool = False) -> tuple[np.ndarray, list[str]]:
    rows = []
    names: list[str] = []
    for cid in cands:
        r = src[cid]
        feats: dict[str, float] = {}
        if feature_set in ("arch", "combined"):
            feats.update(_arch_features(r, cross_scale=cross_scale))
        if feature_set in ("early", "combined"):
            feats.update(_probe_features(r, "n50"))
        if not names:
            names = list(feats.keys())
        rows.append([feats[k] for k in names])
    x = np.array(rows, dtype=float)
    # Missing-value contract (mixed v5/v6 datasets): an absent feature is NaN by
    # this point, never a silent 0.0. All-missing columns carry no signal at all
    # and are dropped (visible in the report by their absence from `features`).
    # Partially-missing columns get a <name>__missing indicator (1 = was absent)
    # plus finite-mean imputation, so ridge sees both the value where measured
    # and the missingness itself. (The impute mean is computed once over the
    # whole matrix -- a tiny LOO leak, acceptable for this diagnostics harness.)
    if x.size:
        nan_mask = np.isnan(x)
        keep_idx: list[int] = []
        indicator_cols: list[np.ndarray] = []
        indicator_names: list[str] = []
        for j, name in enumerate(names):
            col_nan = nan_mask[:, j]
            if col_nan.all():
                continue                     # no row measured it -> drop
            if col_nan.any():
                x[col_nan, j] = x[~col_nan, j].mean()
                indicator_cols.append(col_nan.astype(float))
                indicator_names.append(f"{name}__missing")
            keep_idx.append(j)
        x = x[:, keep_idx]
        names = [names[j] for j in keep_idx]
        if indicator_cols:
            x = np.column_stack([x, *indicator_cols])
            names = names + indicator_names
    return x, names


def _confirmatory_ids(tiers: dict[int, dict[str, dict]]) -> set[str]:
    """Candidate ids in the confirmatory holdout: audit membership is a PER-HORIZON
    draw, so the ``excluded_from_fit`` flag can sit on a single tier's row. Scan
    EVERY tier (mirroring predictor_dataset.is_confirmatory's all-rows rule) so a
    candidate audited at any horizon is held out of every task -- not just tasks
    whose src/dst tiers happen to include the flagged row."""
    ids: set[str] = set()
    for tier_rows in tiers.values():
        for cid, row in tier_rows.items():
            if bool((row.get("selection_context") or {}).get("excluded_from_fit")):
                ids.add(str(cid))
    return ids


def transfer_task(name: str, tiers: dict[int, dict[str, dict]], *,
                  src_tier: int, dst_tier: int, feature_set: str,
                  outcome: str = OUTCOME, cohort: str = "fit") -> dict:
    src, dst = tiers[src_tier], tiers[dst_tier]
    cands = [c for c in dst if c in src]          # candidates present in BOTH
    # Confirmatory holdout: the outcome-blind audit cohort must never enter a FIT.
    # `fit` (default) drops it, `confirmatory` keeps only it, `all` disables the gate.
    if cohort != "all":
        conf = _confirmatory_ids(tiers)
        want = (cohort == "confirmatory")
        cands = [c for c in cands if (c in conf) == want]
    y = np.array([_outcome(dst[c], outcome) for c in cands])
    keep = ~np.isnan(y)
    cands = [c for c, k in zip(cands, keep) if k]
    y = y[keep]
    n = len(cands)
    # Cross-scale detection: if the feature rows span more than one scale profile,
    # absolute same-scale features are dropped programmatically (not just by name).
    scales = {_scale_key(src[c]) for c in cands} | {_scale_key(dst[c]) for c in cands}
    cross_scale = len(scales) > 1
    result: dict = {"task": name, "src_tier": src_tier, "dst_tier": dst_tier,
                    "feature_set": feature_set, "outcome": outcome, "n": n,
                    "cohort": cohort,
                    "cross_scale": cross_scale, "scales": sorted(map(str, scales))}
    if cross_scale and feature_set in ("arch", "combined"):
        result["dropped_absolute_features"] = list(ABSOLUTE_SAME_SCALE_FEATURES)
    if n < 5:
        result["skipped"] = f"only {n} labelled candidates -- too few even for LOO"
        return result

    x, feat_names = _feature_matrix(cands, src, feature_set, cross_scale=cross_scale)
    y_pred = loo_ridge(x, y)
    sr, sp = _spearman(y_pred, y)
    lo, hi = _bootstrap_spearman_ci(y_pred, y)
    k = max(3, n // 4)
    result.update({
        "features": feat_names,
        "loo_spearman": sr, "loo_spearman_pvalue": sp,
        "loo_spearman_ci95": [lo, hi],
        "loo_kendall": _kendall(y_pred, y),
        "loo_mae": float(np.mean(np.abs(y_pred - y))),
        "loo_rmse": float(math.sqrt(np.mean((y_pred - y) ** 2))),
        "topk_lift": _topk_lift(y_pred, y, k),
    })
    # Single-feature diagnostic: which lone early signal ranks best (no model, so it
    # cannot overfit -- the most trustworthy line in the whole report).
    single = {}
    for j, fn in enumerate(feat_names):
        sr_j, sp_j = _spearman(x[:, j], y)
        single[fn] = {"spearman": sr_j, "pvalue": sp_j}
    result["single_feature_spearman"] = dict(
        sorted(single.items(),
               key=lambda kv: (-abs(kv[1]["spearman"])
                               if not math.isnan(kv[1]["spearman"]) else 0)))
    return result


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def _fmt(v, nd=4) -> str:
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.{nd}f}"
    return str(v)


def build_report(rows: list[dict]) -> tuple[str, dict]:
    tiers = by_tier(rows)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    gbm = _gbm_available()

    tasks = []
    specs = [
        ("N50->N200 (arch prior)", 1, 2, "arch"),
        ("N50->N200 (early probe)", 1, 2, "early"),
        ("N50->N200 (combined)", 1, 2, "combined"),
        ("N50->N400 (early probe)", 1, 3, "early"),
        ("N200->N400 (early probe)", 2, 3, "early"),
        ("N200->N400 (combined)", 2, 3, "combined"),
    ]
    for nm, s, d, fs in specs:
        tasks.append(transfer_task(nm, tiers, src_tier=s, dst_tier=d, feature_set=fs))

    metrics = {"model": "numpy_ridge_loo", "gbm_available": gbm,
               "outcome": OUTCOME, "n_by_tier": {t: len(tiers.get(t, {})) for t in (0, 1, 2, 3)},
               "tasks": tasks}

    L = []
    L.append("# Seed-0 Tabular Predictor / Feature Diagnostic\n")
    L.append("**This is a ranking + feature diagnostic, NOT a commit predictor.** "
             "It exists to see whether the cheap early probe carries any rank signal "
             "into the expensive later probe on THIS one real-scale run.\n")
    L.append("## Hard caveats (read before any number)\n")
    L.append("- **Selection bias / censoring is the dominant caveat.** N=50 covers all "
             "200 candidates, but N=200 only the 40 the composite selector promoted and "
             "N=400 only 15. Every transfer metric below is measured INSIDE that "
             "top-ranked survivor set, so correlations and lift are optimistic for the "
             "full population and cannot be read as population-level predictive power.")
    L.append(f"- **Tiny N.** 40 candidates reach N=200, 15 reach N=400. LOO ridge on "
             f"this is a diagnostic ceiling, not a trained model.")
    L.append(f"- **Model fallback.** XGBoost/sklearn are {'available' if gbm else 'ABSENT'} "
             f"in this environment; the model is a numpy closed-form ridge with "
             f"leave-one-out validation. A GBM would overfit 15-40 rows regardless.")
    L.append("- **Promotion is not an outcome.** `promoted_to_next_tier` is null on "
             "every row; the manifest's promotions_per_tier is a deterministic composite "
             "of the logged features, so predicting it merely re-derives the selector "
             "formula (heuristic imitation) -- it is not modelled here.")
    L.append("- **Relative size, not absolute.** The size feature is `lego_param_frac` "
             "(island params / base params), which is scale-invariant. Absolute "
             "`param_mparam_same_scale_only` is kept only as a same-scale diagnostic: a "
             "3M graft is a huge fraction on a 5M base and a small one on the 57M base, "
             "so absolute Mparam means opposite things across scales. This is now "
             "ENFORCED programmatically -- `transfer_task` detects when the feature rows "
             "span more than one scale profile (`cross_scale`) and DROPS the absolute "
             "feature from the matrix (`dropped_absolute_features`), keeping only the "
             "relative `lego_param_frac`. On single-scale seed-0 nothing is dropped.\n")

    L.append("## Rows by tier\n")
    L.append("| Tier | N steps | Candidates |")
    L.append("|---:|---:|---:|")
    for t, ns in ((0, 50), (1, 125), (2, 400), (3, 1000)):
        L.append(f"| {t} | {ns} | {len(tiers.get(t, {}))} |")
    L.append("")

    L.append("## Transfer tasks (LOO ridge)\n")
    L.append("| Task | feat set | n | LOO Spearman | 95% CI | Kendall | MAE | RMSE |")
    L.append("|---|---|---:|---:|---|---:|---:|---:|")
    for t in tasks:
        if t.get("skipped"):
            L.append(f"| {t['task']} | {t['feature_set']} | {t['n']} | "
                     f"_skipped: {t['skipped']}_ | | | | |")
            continue
        ci = t["loo_spearman_ci95"]
        L.append(f"| {t['task']} | {t['feature_set']} | {t['n']} | "
                 f"{_fmt(t['loo_spearman'])} (p={_fmt(t['loo_spearman_pvalue'],3)}) | "
                 f"[{_fmt(ci[0],2)}, {_fmt(ci[1],2)}] | {_fmt(t['loo_kendall'])} | "
                 f"{_fmt(t['loo_mae'],5)} | {_fmt(t['loo_rmse'],5)} |")
    L.append("")

    L.append("## Top-k lift vs random\n")
    L.append("| Task | k | top-k mean | overall mean | lift | top-k recall | random recall |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for t in tasks:
        if t.get("skipped"):
            continue
        tk = t["topk_lift"]
        L.append(f"| {t['task']} | {tk['k']} | {_fmt(tk['topk_mean_actual'],5)} | "
                 f"{_fmt(tk['overall_mean_actual'],5)} | {_fmt(tk['lift_over_mean'],5)} | "
                 f"{_fmt(tk['topk_recall'],2)} | {_fmt(tk['random_recall_expect'],2)} |")
    L.append("")

    L.append("## Single-feature rank signal (no model -> cannot overfit)\n")
    L.append("The most trustworthy view: Spearman of each lone early feature against "
             "the later outcome, within the promoted set.\n")
    for t in tasks:
        if t.get("skipped") or "single_feature_spearman" not in t:
            continue
        L.append(f"### {t['task']} (n={t['n']})\n")
        L.append("| Feature | Spearman | p |")
        L.append("|---|---:|---:|")
        for fn, sv in list(t["single_feature_spearman"].items())[:8]:
            L.append(f"| {fn} | {_fmt(sv['spearman'])} | {_fmt(sv['pvalue'],3)} |")
        L.append("")

    L.append("## Interpretation\n")
    L.append("- Read the single-feature table first: if a cheap N=50 signal (e.g. "
             "`n50_loss_drop_vs_base_last`) rank-correlates with the N=400 outcome even "
             "inside the survivor set, that is a genuine (if optimistic) hint that the "
             "short probe orders candidates the same way the long probe would.")
    L.append("- A LOO Spearman whose 95% CI straddles 0 means the multi-feature model "
             "adds nothing trustworthy at this N -- expected, and not a failure.")
    L.append("- None of this licenses a commit decision or a learned selector on the "
             "real base. The next real signal must come from either more seeds at this "
             "scale or a scale-transfer test (see the scale-1 pilot protocol).\n")

    return "\n".join(L) + "\n", metrics


def main() -> int:
    rows = load_rows()
    report, metrics = build_report(rows)
    (RESULTS / "predictor_seed0_report.md").write_text(report, encoding="utf-8")
    (RESULTS / "predictor_seed0_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"# report  -> {RESULTS / 'predictor_seed0_report.md'}")
    print(f"# metrics -> {RESULTS / 'predictor_seed0_metrics.json'}")
    print(f"# gbm_available={metrics['gbm_available']}  model={metrics['model']}")
    for t in metrics["tasks"]:
        if t.get("skipped"):
            print(f"  {t['task']:<32} n={t['n']:<3} SKIPPED ({t['skipped']})")
        else:
            print(f"  {t['task']:<32} n={t['n']:<3} "
                  f"LOO Spearman={_fmt(t['loo_spearman'])} "
                  f"topk_lift={_fmt(t['topk_lift']['lift_over_mean'],5)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
