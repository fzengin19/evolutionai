"""Predictor cross-scale feature-gating acceptance (CPU, no training).

Reviewer task 4: when a predictor pools rows from MORE THAN ONE scale profile, the
absolute same-scale param feature (`param_mparam_same_scale_only`) must be dropped
PROGRAMMATICALLY, while the relative `lego_param_frac` is kept. On a single scale the
absolute feature is retained (a harmless same-scale diagnostic).

  (A) _arch_features drops the absolute feature under cross_scale, keeps lego_param_frac;
  (B) _feature_matrix column names exclude the absolute feature only when cross_scale;
  (C) _scale_key: a seed-0 row (no scale block) reads as the scale-10 reference;
  (D) transfer_task auto-detects a multi-scale candidate set and drops the absolute
      feature from the fitted matrix (single-scale keeps it).
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_tabular_predictor as TP  # noqa: E402

ABS = "param_mparam_same_scale_only"


def _row(cid: str, *, scale=None, base=None, params=1_000_000, drop=0.1,
         tier=1) -> dict:
    r = {
        "candidate_id": cid, "tier": tier, "N": 50,
        "generator_metadata": {
            "attention_sequence": ["softmax"], "depth": 1,
            "ffn_hidden_mult_sequence": [3.0], "trainable_param_count": params,
            "hyper_ports": [0]},
        "features": {
            "loss_drop_vs_base_last": drop, "early_slope": -0.1, "late_slope": -0.05,
            "improvement_acceleration": 0.01, "island_grad_alive_ratio": 0.9,
            "max_loss_spike_pct": 1.0},
    }
    if scale is not None:
        r["scale"] = scale                 # the new numeric field
    if base is not None:
        r["built_param_count"] = base      # the new measured-base field
    return r


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


def main() -> int:
    checks: list[bool] = []
    row = _row("c", scale=1, base=8_896_146)

    # (A) _arch_features gating -------------------------------------------------------
    same = TP._arch_features(row, cross_scale=False)
    cross = TP._arch_features(row, cross_scale=True)
    checks.append(_check(
        "A absolute dropped under cross_scale, lego_param_frac kept",
        ABS in same and ABS not in cross
        and "lego_param_frac" in same and "lego_param_frac" in cross))

    # (B) _feature_matrix column names ------------------------------------------------
    src = {"c": row}
    _x1, names_same = TP._feature_matrix(["c"], src, "combined", cross_scale=False)
    _x2, names_cross = TP._feature_matrix(["c"], src, "combined", cross_scale=True)
    checks.append(_check(
        "B matrix columns exclude absolute only when cross_scale",
        ABS in names_same and ABS not in names_cross
        and "lego_param_frac" in names_cross))

    # (C) _scale_key: seed-0 (no scale block) -> reference scale 10 --------------------
    checks.append(_check(
        "C seed-0 row reads as reference scale 10",
        TP._scale_key({"generator_metadata": {}}) == TP.REFERENCE_SCALE_INDEX_DEFAULT
        and TP._scale_key(_row("z", scale=1)) == 1))

    # (D) transfer_task auto-detects pooled scales ------------------------------------
    def _tiers(multi: bool):
        s1, s2 = {}, {}
        for i in range(8):
            sc = (1 if (multi and i % 2 == 0) else 10)
            base = 8_896_146 if sc == 1 else 57_364_307
            s1[f"c{i}"] = _row(f"c{i}", scale=sc, base=base, drop=0.1 + 0.01 * i, tier=1)
            s2[f"c{i}"] = _row(f"c{i}", scale=sc, base=base, drop=0.2 + 0.01 * i, tier=2)
        return {1: s1, 2: s2}

    multi = TP.transfer_task("multi", _tiers(True), src_tier=1, dst_tier=2, feature_set="combined")
    single = TP.transfer_task("single", _tiers(False), src_tier=1, dst_tier=2, feature_set="combined")
    checks.append(_check(
        "D transfer_task drops absolute when scales pooled, keeps single-scale",
        multi["cross_scale"] is True and ABS not in multi["features"]
        and multi.get("dropped_absolute_features") == [ABS]
        and single["cross_scale"] is False and ABS in single["features"],
        f"multi.scales={multi['scales']} single.scales={single['scales']}"))

    # (E) confirmatory audit cohort is held out of the FIT (task P1) --------------------
    # The audit flag sits on ONE tier only (k0 at tier 2), and the task is 1->3,
    # which does NOT include tier 2 -- so the holdout must be derived from ALL tiers,
    # not just the task's src/dst rows.
    def _tiers_conf():
        s1, s2, s3 = {}, {}, {}
        for i in range(6):
            s1[f"k{i}"] = _row(f"k{i}", scale=10, base=57_364_307, drop=0.10 + 0.01 * i, tier=1)
            r2 = _row(f"k{i}", scale=10, base=57_364_307, drop=0.15 + 0.01 * i, tier=2)
            s3[f"k{i}"] = _row(f"k{i}", scale=10, base=57_364_307, drop=0.20 + 0.01 * i, tier=3)
            if i == 0:      # audited at tier 2 ONLY (not in the 1->3 task rows)
                r2["selection_context"] = {"excluded_from_fit": True}
            s2[f"k{i}"] = r2
        return {1: s1, 2: s2, 3: s3}

    t = _tiers_conf()
    fit = TP.transfer_task("fit", t, src_tier=1, dst_tier=3, feature_set="combined",
                           cohort="fit")
    alln = TP.transfer_task("all", t, src_tier=1, dst_tier=3, feature_set="combined",
                            cohort="all")
    conf = TP.transfer_task("conf", t, src_tier=1, dst_tier=3, feature_set="combined",
                            cohort="confirmatory")
    checks.append(_check(
        "E confirmatory held out across ALL tiers (audit at a non-task tier still drops)",
        fit["n"] == 5 and alln["n"] == 6 and conf["n"] == 1 and fit["cohort"] == "fit"))

    ok = all(checks)
    print(f"\n{'ALL PASS' if ok else 'FAILURES PRESENT'} ({sum(checks)}/{len(checks)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
