"""Outcome-blind audit + typed promotion decisions (Phase B, roadmap section 7).

A purely predictor/composite-ranked promotion would make every deep-label a
selected sample, biasing the predictor's own training data. So each deep tier
reserves at least ``AUDIT_FRACTION`` of its budget for an OUTCOME-BLIND audit:
candidates drawn RANDOMLY (deterministic seeded draw) from the safety-passed
eligible pool BEFORE the deeper outcome is observed. Audit members are the
confirmatory cohort -- excluded from predictor fitting.

Pure and resume-safe: the eligible pool is recomputed from the logged prev-tier
rows, sorted by candidate id, and the seeded draw is a function of (seed, horizon)
only, so the same rows + same seed yield byte-identical audit membership across a
restart. This module owns no I/O and imports nothing heavy, so it is unit-testable.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, asdict
from math import ceil
from typing import Any, Callable

AUDIT_FRACTION = 0.20
DIVERSITY_MAX_PER_SIGNATURE = 6
# Council 2026-07-12: capped, seeded-uniform rescue lane for QUARANTINED
# (soft-broken: gate shock / transient spike, no hard flag) candidates. Rescue
# members get the deeper probe so the predictor sees shock-then-recover
# examples; they never enter the ranked pool.
RESCUE_QUOTA = 30


def audit_quota_for(k: int | None) -> int:
    """At least 20% of a deep-label budget goes to the outcome-blind audit. A tier
    with no numeric budget (the safety pass) has no audit."""
    if not k or int(k) <= 0:
        return 0
    return max(1, ceil(AUDIT_FRACTION * int(k)))


def _seeded_draw(label: str, eligible_ids: list[str], quota: int, *,
                 seed: int, horizon: int) -> list[str]:
    """Deterministic uniform draw WITHOUT temporal bias: ids are sorted, the rng
    is a pure function of (label, seed, horizon), so a resume reproduces the
    identical membership. quota >= pool -> the whole pool (include-all)."""
    ids = sorted(eligible_ids)
    quota = min(int(quota), len(ids))
    if quota <= 0 or not ids:
        return []
    rng = random.Random(f"{label}:{int(seed)}:{int(horizon)}")
    return sorted(rng.sample(ids, quota))


def _seeded_audit(eligible_ids: list[str], quota: int, *, seed: int, horizon: int) -> list[str]:
    return _seeded_draw("outcome_blind_audit", eligible_ids, quota,
                        seed=seed, horizon=horizon)


def birth_audit_draw(candidate_ids: list[str], quota: int, *, seed: int) -> list[str]:
    """The LADDER-2 birth-random stream: a seeded uniform draw over the WHOLE
    generation at birth, before any probe outcome exists (judge #4). Pure in
    (ids, quota, seed), so resume reproduces identical membership."""
    return _seeded_draw("birth_random_audit", candidate_ids, quota,
                        seed=seed, horizon=0)


@dataclass(frozen=True)
class PromotionDecision:
    candidate_id: str
    horizon: int
    selection_reason: str
    is_audit: bool
    selection_probability: float | None
    probability_origin: str
    decision_input_horizon: int | None
    eligible_pool_size: int
    audit_quota: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PromotionPlan:
    horizon: int
    decision_input_horizon: int | None
    promoted: tuple[str, ...]   # audit, ranked, bottom, birth, rescue (stable)
    audit: tuple[str, ...]
    ranked: tuple[str, ...]
    eligible_pool_size: int
    audit_quota: int
    seed: int
    decisions: dict[str, PromotionDecision]
    rescue: tuple[str, ...] = ()
    rescue_pool_size: int = 0
    rescue_quota: int = 0
    # LADDER-2 strata (council 2026-07-13): guaranteed failure-tail labels +
    # the independent birth-random stream (selection-suppression control).
    bottom: tuple[str, ...] = ()
    birth: tuple[str, ...] = ()
    birth_attrition: tuple[str, ...] = ()   # birth members lost to quarantine

    def membership(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "decision_input_horizon": self.decision_input_horizon,
            "eligible_pool_size": self.eligible_pool_size,
            "audit_quota": self.audit_quota,
            "seed": self.seed,
            "audit": list(self.audit),
            "ranked": list(self.ranked),
            "bottom": list(self.bottom),
            "birth": list(self.birth),
            "birth_attrition": list(self.birth_attrition),
            "rescue": list(self.rescue),
            "rescue_pool_size": self.rescue_pool_size,
            "rescue_quota": self.rescue_quota,
            "decisions": [self.decisions[c].to_dict() for c in self.promoted],
        }


def _rescue_lane(
    rescue_pool_ids: list[str],
    rescue_k: int,
    *,
    horizon: int,
    decision_input_horizon: int | None,
    seed: int,
    eligible_pool: int,
    audit_quota: int,
) -> tuple[list[str], int, dict[str, PromotionDecision]]:
    """Seeded-uniform rescue draw from the QUARANTINED pool (soft-broken only).
    Inclusion probability is quota/pool and is logged on every rescue decision
    (council: selection-bias control -- rescue is never 'first N shocks')."""
    pool = len(set(rescue_pool_ids))
    rescue = _seeded_draw("quarantine_rescue", list(set(rescue_pool_ids)),
                          rescue_k, seed=seed, horizon=horizon)
    prob = (len(rescue) / pool) if pool else None
    decisions = {
        cid: PromotionDecision(
            cid, horizon, "quarantine_rescue", False, prob,
            "rescue_quota_over_quarantine_pool", decision_input_horizon,
            eligible_pool, audit_quota)
        for cid in rescue}
    return rescue, pool, decisions


def build_promotion_plan(
    prev_rows: list[dict],
    k: int | None,
    *,
    horizon: int,
    decision_input_horizon: int | None,
    seed: int,
    composite_fn: Callable[[list[dict]], dict[str, float]],
    signature_fn: Callable[[dict], tuple],
    unranked_reason: str = "safety_pass",
    max_per_signature: int = DIVERSITY_MAX_PER_SIGNATURE,
    rescue_pool_ids: list[str] | None = None,
    rescue_k: int = 0,
    strata: dict[str, int] | None = None,
    birth_ids: list[str] | None = None,
) -> PromotionPlan:
    """Split the promotion budget into an outcome-blind audit draw + a ranked
    remainder + an optional capped rescue draw from the quarantined pool.
    ``k is None`` (the safety pass) promotes every safety-passed candidate with
    no audit (rescue still applies). Rescue members never displace a ranked or
    audit slot: they are an ADDITIVE, separately-logged cohort.

    LADDER-2 (``strata`` given): the budget is {"top", "random", "bottom"} --
    ``random`` is the seeded outcome-blind audit, ``top`` the composite-ranked
    winners, ``bottom`` the composite-ranked TAIL (guaranteed failure labels).
    ``birth_ids`` (drawn at generation birth, before any outcome) are ADDITIVE:
    still-eligible members join with reason ``birth_random_audit``; quarantined
    ones are recorded as ``birth_attrition`` -- never silently dropped."""
    if strata is not None:
        return _build_stratified_plan(
            prev_rows, strata, horizon=horizon,
            decision_input_horizon=decision_input_horizon, seed=seed,
            composite_fn=composite_fn, signature_fn=signature_fn,
            max_per_signature=max_per_signature,
            rescue_pool_ids=rescue_pool_ids or [], rescue_k=rescue_k,
            birth_ids=birth_ids or [])
    survivors = [r for r in prev_rows if not r.get("objective_broken", False)]
    eligible_ids = sorted(str(r["candidate_id"]) for r in survivors)
    pool = len(eligible_ids)

    if k is None:
        rescue, rescue_pool, rescue_dec = _rescue_lane(
            rescue_pool_ids or [], rescue_k, horizon=horizon,
            decision_input_horizon=decision_input_horizon, seed=seed,
            eligible_pool=pool, audit_quota=0)
        decisions = {
            cid: PromotionDecision(cid, horizon, unranked_reason, False, None,
                                   "unavailable", decision_input_horizon, pool, 0)
            for cid in eligible_ids}
        decisions.update(rescue_dec)
        promoted = tuple(eligible_ids) + tuple(rescue)
        return PromotionPlan(horizon, decision_input_horizon, promoted,
                             (), tuple(eligible_ids), pool, 0, int(seed), decisions,
                             tuple(rescue), rescue_pool, int(rescue_k))

    audit = _seeded_audit(eligible_ids, audit_quota_for(k), seed=seed, horizon=horizon)
    audit_set = set(audit)
    prob = (len(audit) / pool) if pool else None

    remaining = [r for r in survivors if str(r["candidate_id"]) not in audit_set]
    scores = composite_fn(remaining)
    ordered = sorted(remaining, key=lambda r: scores[str(r["candidate_id"])], reverse=True)
    ranked_budget = int(k) - len(audit)
    ranked: list[str] = []
    per_sig: dict[tuple, int] = defaultdict(int)
    for r in ordered:
        if len(ranked) >= ranked_budget:
            break
        sig = signature_fn(r)
        if per_sig[sig] >= max_per_signature:
            continue
        per_sig[sig] += 1
        ranked.append(str(r["candidate_id"]))

    decisions: dict[str, PromotionDecision] = {}
    for cid in audit:
        decisions[cid] = PromotionDecision(
            cid, horizon, "outcome_blind_audit", True, prob, "m_over_eligible_pool",
            decision_input_horizon, pool, len(audit))
    for cid in ranked:
        decisions[cid] = PromotionDecision(
            cid, horizon, "ranked_promotion", False, None, "unavailable",
            decision_input_horizon, pool, len(audit))
    rescue, rescue_pool, rescue_dec = _rescue_lane(
        rescue_pool_ids or [], rescue_k, horizon=horizon,
        decision_input_horizon=decision_input_horizon, seed=seed,
        eligible_pool=pool, audit_quota=len(audit))
    decisions.update(rescue_dec)
    promoted = tuple(audit) + tuple(ranked) + tuple(rescue)
    return PromotionPlan(horizon, decision_input_horizon, promoted, tuple(audit),
                         tuple(ranked), pool, len(audit), int(seed), decisions,
                         tuple(rescue), rescue_pool, int(rescue_k))


def _build_stratified_plan(
    prev_rows: list[dict],
    strata: dict[str, int],
    *,
    horizon: int,
    decision_input_horizon: int | None,
    seed: int,
    composite_fn: Callable[[list[dict]], dict[str, float]],
    signature_fn: Callable[[dict], tuple],
    max_per_signature: int,
    rescue_pool_ids: list[str],
    rescue_k: int,
    birth_ids: list[str],
) -> PromotionPlan:
    """LADDER-2 three-strata promotion: random audit + composite-ranked top
    (diversity-capped) + composite-ranked bottom, plus the additive birth
    stream. Pure and seeded -- identical rows + seed => identical membership."""
    survivors = [r for r in prev_rows if not r.get("objective_broken", False)]
    eligible_ids = sorted(str(r["candidate_id"]) for r in survivors)
    pool = len(eligible_ids)

    audit = _seeded_audit(eligible_ids, int(strata.get("random", 0)),
                          seed=seed, horizon=horizon)
    audit_set = set(audit)
    prob = (len(audit) / pool) if pool else None

    remaining = [r for r in survivors if str(r["candidate_id"]) not in audit_set]
    scores = composite_fn(remaining)
    ordered = sorted(remaining, key=lambda r: scores[str(r["candidate_id"])],
                     reverse=True)
    ranked: list[str] = []
    per_sig: dict[tuple, int] = defaultdict(int)
    for r in ordered:
        if len(ranked) >= int(strata.get("top", 0)):
            break
        sig = signature_fn(r)
        if per_sig[sig] >= max_per_signature:
            continue
        per_sig[sig] += 1
        ranked.append(str(r["candidate_id"]))
    taken = audit_set | set(ranked)
    bottom = [str(r["candidate_id"]) for r in reversed(ordered)
              if str(r["candidate_id"]) not in taken][:int(strata.get("bottom", 0))]
    taken |= set(bottom)

    # Birth stream: additive, outcome-blind by construction (membership fixed at
    # generation birth). Members no longer eligible (quarantined/hard-broken at
    # an earlier horizon) close as ledgered attrition.
    eligible_set = set(eligible_ids)
    birth = [c for c in sorted(set(birth_ids))
             if c in eligible_set and c not in taken]
    birth_attrition = [c for c in sorted(set(birth_ids)) if c not in eligible_set]

    decisions: dict[str, PromotionDecision] = {}
    for cid in audit:
        decisions[cid] = PromotionDecision(
            cid, horizon, "outcome_blind_audit", True, prob, "m_over_eligible_pool",
            decision_input_horizon, pool, len(audit))
    for cid in ranked:
        decisions[cid] = PromotionDecision(
            cid, horizon, "ranked_promotion", False, None, "unavailable",
            decision_input_horizon, pool, len(audit))
    for cid in bottom:
        decisions[cid] = PromotionDecision(
            cid, horizon, "bottom_audit", False, None, "bottom_of_composite",
            decision_input_horizon, pool, len(audit))
    for cid in birth:
        decisions[cid] = PromotionDecision(
            cid, horizon, "birth_random_audit", True,
            None, "fixed_at_generation_birth", decision_input_horizon,
            pool, len(audit))
    rescue, rescue_pool, rescue_dec = _rescue_lane(
        rescue_pool_ids, rescue_k, horizon=horizon,
        decision_input_horizon=decision_input_horizon, seed=seed,
        eligible_pool=pool, audit_quota=len(audit))
    decisions.update(rescue_dec)
    promoted = (tuple(audit) + tuple(ranked) + tuple(bottom) + tuple(birth)
                + tuple(rescue))
    return PromotionPlan(horizon, decision_input_horizon, promoted, tuple(audit),
                         tuple(ranked), pool, len(audit), int(seed), decisions,
                         tuple(rescue), rescue_pool, int(rescue_k),
                         tuple(bottom), tuple(birth), tuple(birth_attrition))
