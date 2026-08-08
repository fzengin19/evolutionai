"""A3 -- three-part winner gate (PURE: no evolutionai / torch import).

Given the A/B result + cost vector for each SURVIVING candidate, decide the
generation's winner (or NO-GO). The three parts (campaign plan section 3):
  1. MATERIAL improvement vs the frozen base -- only candidates whose A/B CI
     cleared the margin (``material_improvement``) are eligible.
  2. COST-NORMALIZED best -- rank the material candidates by improvement PER
     unit cost (the binding cost dimension), not raw improvement.
  3. ACCEPTABLE uncertainty -- the top's improvement CI must be separated from
     the runner-up's; if they overlap it is a TIE and the CHEAPER one is taken.

A generation with no material candidate is a real NO-GO outcome (the caller runs
the escalation ladder), never a silent "retry".
"""
from __future__ import annotations


def _cost_of(cand: dict, cost_key: str) -> float:
    v = (cand.get("cost") or {}).get(cost_key)
    return max(float(v), 1e-12) if v is not None else float("inf")


def _score(cand: dict, cost_key: str) -> float:
    # improvement per unit cost; +inf cost -> 0 score
    imp = float(cand["ab"]["mean_delta"])
    c = _cost_of(cand, cost_key)
    return imp / c if c not in (0.0, float("inf")) else 0.0


def select_winner(candidates: list[dict], *, cost_key: str) -> dict:
    """Return {winner, verdict, reason, ranking}. `winner` is a candidate dict or
    None. Each candidate: {name, ab:{material_improvement, mean_delta, ci_low,
    ci_high}, cost:{...}}."""
    material = [c for c in candidates if c["ab"].get("material_improvement")]
    if not material:
        return {"winner": None, "verdict": "NO-GO",
                "reason": "no candidate cleared the material margin", "ranking": []}

    ranked = sorted(material, key=lambda c: _score(c, cost_key), reverse=True)
    names = [(c["name"], round(_score(c, cost_key), 6)) for c in ranked]
    if len(ranked) == 1:
        return {"winner": ranked[0], "verdict": "GO",
                "reason": "sole material candidate", "ranking": names}

    top, runner = ranked[0], ranked[1]
    # CI-separated LEAD on the raw improvement (cost is a deterministic
    # normaliser, so improvement-CI separation carries the uncertainty).
    ci_separated = float(top["ab"]["ci_low"]) > float(runner["ab"]["ci_high"])
    if ci_separated:
        return {"winner": top, "verdict": "GO",
                "reason": "cost-normalized best, CI-separated from runner-up",
                "ranking": names}
    # tie -> take the cheaper of the top two
    cheaper = min((top, runner), key=lambda c: _cost_of(c, cost_key))
    return {"winner": cheaper, "verdict": "GO",
            "reason": "top two are a CI tie -> take the cheaper", "ranking": names}
