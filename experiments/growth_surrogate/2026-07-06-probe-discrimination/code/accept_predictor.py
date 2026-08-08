"""Tabular-predictor acceptance (pure CPU, runs on the seed-0 dataset).

  (A) LOO ridge is honest: on a synthetic y = linear(X)+noise it recovers a high
      LOO Spearman; on y = pure noise the LOO Spearman is near zero (the validator
      does not leak the held-out point);
  (B) top-k lift math: a perfect ranker recovers the true top-k (recall 1.0) and a
      reversed ranker recovers none (recall 0.0);
  (C) the real report/metrics build over the 455-row dataset, joins tiers to the
      right counts (N200=40, N400=15), and every task carries the caveat-bearing
      fields (n, LOO Spearman, bootstrap CI, top-k lift).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import train_tabular_predictor as P  # noqa: E402


def main() -> int:
    rng = np.random.default_rng(0)
    n, d = 40, 4
    x = rng.normal(size=(n, d))
    w = np.array([2.0, -1.0, 0.5, 0.0])

    # (A) signal recovered, noise not leaked
    y_sig = x @ w + 0.1 * rng.normal(size=n)
    y_noise = rng.normal(size=n)
    sr_sig, _ = P._spearman(P.loo_ridge(x, y_sig), y_sig)
    sr_noise, _ = P._spearman(P.loo_ridge(x, y_noise), y_noise)
    ok_a = sr_sig > 0.8 and abs(sr_noise) < 0.5
    print(f"(A) LOO ridge honest (signal>0.8, noise~0): {'PASS' if ok_a else 'FAIL'}"
          f"  (signal={sr_sig:.3f}, noise={sr_noise:.3f})")

    # (B) top-k lift math
    y = np.arange(10, dtype=float)
    perfect = P._topk_lift(y.copy(), y, k=3)          # pred == actual
    reversed_ = P._topk_lift(-y, y, k=3)              # pred reversed
    ok_b = perfect["topk_recall"] == 1.0 and reversed_["topk_recall"] == 0.0
    print(f"(B) top-k lift recall math          : {'PASS' if ok_b else 'FAIL'}"
          f"  (perfect={perfect['topk_recall']}, reversed={reversed_['topk_recall']})")

    # (C) real report over the seed-0 dataset
    ok_c = True
    if not P.DATASET.exists():
        ok_c = False
        print("(C) real report build               : FAIL  (dataset missing)")
    else:
        rows = P.load_rows()
        report, metrics = P.build_report(rows)
        nbt = metrics["n_by_tier"]
        tasks = {t["task"]: t for t in metrics["tasks"]}
        n200 = tasks.get("N50->N200 (combined)", {})
        n400 = tasks.get("N200->N400 (combined)", {})
        fields_ok = all(
            k in n200 for k in ("n", "loo_spearman", "loo_spearman_ci95",
                                "topk_lift", "single_feature_spearman"))
        ok_c = (nbt.get(2) == 40 and nbt.get(3) == 15
                and n200.get("n") == 40 and n400.get("n") == 15
                and fields_ok and "Selection bias" in report
                and metrics["gbm_available"] in (True, False))
        print(f"(C) real report build + joins + caveat: {'PASS' if ok_c else 'FAIL'}"
              f"  (n200={n200.get('n')}, n400={n400.get('n')}, fields={fields_ok})")

    allok = ok_a and ok_b and ok_c
    print(f"\nPREDICTOR ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
