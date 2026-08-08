"""A3 acceptance -- winner gate (pure, instant).

  (A) no material candidate -> NO-GO (winner None);
  (B) one material -> it wins;
  (C) two material, top CI-separated + best per-cost -> top;
  (D) two material, CI overlap -> TIE -> the cheaper wins;
  (E) cost normalization: a higher RAW improvement at much higher cost loses to
      a cheaper modest improvement (the frozen-base paradigm's whole point).
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from winner import select_winner  # noqa: E402

KEY = "c"


def cand(name, material, mean, lo, hi, cost):
    return {"name": name,
            "ab": {"material_improvement": material, "mean_delta": mean,
                   "ci_low": lo, "ci_high": hi},
            "cost": {KEY: cost}}


def main() -> int:
    # (A) no material -> NO-GO
    a = select_winner([cand("x", False, 0.0, -0.01, 0.01, 10),
                       cand("y", False, 0.0, -0.01, 0.01, 10)], cost_key=KEY)
    ok_a = a["verdict"] == "NO-GO" and a["winner"] is None

    # (B) one material -> it wins
    b = select_winner([cand("x", True, 0.05, 0.04, 0.06, 10),
                       cand("y", False, 0.0, -0.01, 0.01, 10)], cost_key=KEY)
    ok_b = b["winner"] and b["winner"]["name"] == "x"

    # (C) two material, top CI-separated + best per-cost -> top
    c = select_winner([cand("hi", True, 0.10, 0.08, 0.12, 10),
                       cand("lo", True, 0.04, 0.02, 0.05, 10)], cost_key=KEY)
    ok_c = c["winner"]["name"] == "hi" and "CI-separated" in c["reason"]

    # (D) CI overlap -> tie -> cheaper wins (top-by-score is "b", but overlaps
    # with "a"; cheaper of the two is taken)
    d = select_winner([cand("pricey", True, 0.06, 0.02, 0.10, 10),
                       cand("cheap", True, 0.05, 0.03, 0.08, 5)], cost_key=KEY)
    ok_d = d["winner"]["name"] == "cheap" and "tie" in d["reason"]

    # (E) cost normalization: raw-bigger-but-expensive loses to cheap-modest
    e = select_winner([cand("expensive", True, 0.10, 0.09, 0.11, 100),
                       cand("efficient", True, 0.03, 0.025, 0.035, 10)], cost_key=KEY)
    ok_e = e["winner"]["name"] == "efficient"

    for label, ok, res in [("(A) no material -> NO-GO      ", ok_a, a),
                           ("(B) one material -> it wins   ", ok_b, b),
                           ("(C) CI-separated -> top        ", ok_c, c),
                           ("(D) CI overlap -> cheaper      ", ok_d, d),
                           ("(E) cost-normalized winner     ", ok_e, e)]:
        w = res["winner"]["name"] if res["winner"] else "None"
        print(f"{label}: {'PASS' if ok else 'FAIL'}  (winner={w}, {res['verdict']})")

    allok = ok_a and ok_b and ok_c and ok_d and ok_e
    print(f"\nA3 ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
