"""Candidate sampling — fill the K=5 tournament slots.

Default slot allocation:
  1 no_op  +  4 uniform

A candidate is a (slot_role, action_or_None) pair the orchestrator hands to
the prober. The sampler is stateless except for the arena_log it inspects;
the same `recent_rows` input always yields the same slate (given an `rng`).

Exploit and smart-explore slots still exist behind config overrides, but the
default policy keeps positive winner feedback disabled.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from mind.config import SELECTION, SelectionConfig
from mind.evolution.action_utils import action_family
from mind.signals.candidates import topology_target_candidates


@dataclass(frozen=True)
class Candidate:
    """One sampled candidate. `action=None` means no_op (no mutation)."""
    slot_role: str
    action: str | None

    @property
    def is_no_op(self) -> bool:
        return self.slot_role == "no_op"


def _top_winners(rows: list[dict], n: int) -> list[str]:
    """Distinct winning actions from `rows`, most-recent first.

    A "winner" row has `is_winner=True` AND a non-null action. Duplicates are
    de-duplicated keeping the most-recent appearance.
    """
    seen: list[str] = []
    seen_set: set[str] = set()
    # rows arrive oldest-first; we want most-recent first.
    for r in reversed(rows):
        if not r.get("is_winner"):
            continue
        a = r.get("action")
        if not a or a in seen_set:
            continue
        seen.append(a)
        seen_set.add(a)
        if len(seen) >= n:
            break
    return seen


def _near_miss_actions(rows: list[dict], no_op_threshold_field: str = "composite_score") -> list[str]:
    """Actions whose composite beat no_op in their tournament but didn't win."""
    by_t: dict[int, list[dict]] = {}
    for r in rows:
        by_t.setdefault(r["tournament_id"], []).append(r)
    out: list[str] = []
    for tid, group in by_t.items():
        no_op = next((g for g in group if g.get("action") is None), None)
        if no_op is None or no_op.get(no_op_threshold_field) is None:
            continue
        no_op_score = no_op[no_op_threshold_field]
        for g in group:
            if g.get("action") is None or g.get("is_winner"):
                continue
            score = g.get(no_op_threshold_field)
            if score is None:
                continue
            if score > no_op_score:
                out.append(g["action"])
    return out


def _action_family(action: str) -> str:
    fam = action_family(action)
    return fam if fam is not None else action


def _least_tried_action(
    available: list[str],
    family_counts: dict[str, int],
    rng: np.random.Generator,
) -> str | None:
    """Pick a uniformly random action from the least-tried family."""
    if not available:
        return None
    counts = [(family_counts.get(_action_family(a), 0), a) for a in available]
    min_count = min(c for c, _ in counts)
    candidates = [a for c, a in counts if c == min_count]
    return str(rng.choice(candidates))


def sample_candidates_for_triage(
    available_actions: Iterable[str],
    n: int,
    rng: np.random.Generator,
    blacklist: set[str] | None = None,
    recent_rows: list[dict] | None = None,
    family_bias_n: int = 0,
    *,
    signal_snapshot=None,
    topology_signal_bias_n: int = 4,
) -> list[Candidate]:
    """Faz 14 stage-1 sampler — uniform breadth with optional near-miss family bias.

    Stage-1 wants to *survey* the action space, not bias toward recent winners.
    Returns up to `n` distinct actions sampled without replacement; all carry
    slot_role="triage" so downstream telemetry can distinguish them from
    stage-2 candidates. Caller must wrap survivors with proper slot_roles
    before handing them to the stage-2 evaluator.

    The slot-based exploit/explore biases live in `sample_candidates` and run
    on the survivor set in stage-2 — keeping that signal exactly the same as
    the V0 single-stage tournament.

    Near-miss family bias (user directive, Faz 14.F):
      If `recent_rows` contains near-miss actions (composite > no_op, didn't
      win), reserve up to `family_bias_n` of the stage-1 slots for actions
      sharing those families. The exact near-miss action is NOT excluded —
      it's in the family pool and may be drawn at its uniform share. Remaining
      slots fill uniformly from the rest of the pool. With `family_bias_n=0`
      or no near-miss in `recent_rows`, behavior is identical to pure uniform.
    """
    pool = [a for a in available_actions if not blacklist or a not in blacklist]
    if not pool:
        return []
    take = min(n, len(pool))

    biased_picks: list[str] = []
    if signal_snapshot is not None and topology_signal_bias_n > 0:
        targets = set(topology_target_candidates(signal_snapshot, top_k=topology_signal_bias_n))
        if targets:
            topo_pool = [
                a for a in pool
                if a.startswith("topology:")
                and _topology_layer(a) in targets
            ]
            if topo_pool:
                topo_take = min(topology_signal_bias_n, len(topo_pool), take)
                topo_arr = rng.choice(topo_pool, size=topo_take, replace=False)
                biased_picks.extend(str(a) for a in topo_arr)
    if family_bias_n > 0 and recent_rows:
        near_miss_pool = [a for a in _near_miss_actions(recent_rows) if a in pool]
        if near_miss_pool:
            nm_families = {_action_family(a) for a in near_miss_pool}
            family_pool = [a for a in pool if _action_family(a) in nm_families]
            if family_pool:
                bias_take = min(family_bias_n, len(family_pool), max(0, take - len(biased_picks)))
                biased_arr = rng.choice(family_pool, size=bias_take, replace=False)
                biased_picks.extend(str(a) for a in biased_arr if str(a) not in set(biased_picks))

    biased_set = set(biased_picks)
    remaining_pool = [a for a in pool if a not in biased_set]
    remaining_take = take - len(biased_picks)
    if remaining_take > 0 and remaining_pool:
        size = min(remaining_take, len(remaining_pool))
        remaining_arr = rng.choice(remaining_pool, size=size, replace=False)
        biased_picks.extend(str(a) for a in remaining_arr)

    return [Candidate(slot_role="triage", action=a) for a in biased_picks]


def _topology_layer(action: str) -> int | None:
    try:
        body = action[len("topology:"):]
        layer, _ = body.split(".", 1)
        return int(layer)
    except Exception:
        return None


def sample_candidates(
    available_actions: Iterable[str],
    recent_rows: list[dict],
    rng: np.random.Generator,
    cfg: SelectionConfig = SELECTION,
    blacklist: set[str] | None = None,
) -> list[Candidate]:
    """Build the K=5 candidate slate for one tournament.

    `available_actions`: every legal atom-swap from `enumerate_actions(model)`.
    `recent_rows`: arena_log records from the last N tournaments (orchestrator's
                   choice of window; sampler doesn't paginate).
    `rng`: numpy Generator — caller controls determinism.
    `blacklist`: set of action names temporarily excluded from the pool
                 (watchdog rollback adds entries here for `blacklist_ttl_steps`).
    """
    pool = [a for a in available_actions if not blacklist or a not in blacklist]
    family_counts = Counter(_action_family(a) for a in (r.get("action") for r in recent_rows) if a)

    slots = dict(cfg.slots)
    out: list[Candidate] = []

    # ----- no_op -----------------------------------------------------------
    for _ in range(slots.get("no_op", 1)):
        out.append(Candidate(slot_role="no_op", action=None))

    # ----- exploit ---------------------------------------------------------
    exploit_n = slots.get("exploit", 0)
    winners = [a for a in _top_winners(recent_rows, n=exploit_n) if a in pool]
    for action in winners[:exploit_n]:
        out.append(Candidate(slot_role="exploit", action=action))
    # Fall-through: cold start or fewer winners than slots → uniform fillers.
    remaining_exploit = exploit_n - len(winners[:exploit_n])
    for _ in range(remaining_exploit):
        if not pool:
            break
        out.append(Candidate(slot_role="exploit_fallback_uniform", action=str(rng.choice(pool))))

    # ----- smart_explore ---------------------------------------------------
    explore_n = slots.get("smart_explore", 0)
    near_miss_pool = [a for a in _near_miss_actions(recent_rows) if a in pool]
    chosen_explore: list[str] = []
    if explore_n > 0 and near_miss_pool:
        # Same family as a near-miss → pick another action in that family.
        nm_families = {_action_family(a) for a in near_miss_pool}
        family_pool = [a for a in pool if _action_family(a) in nm_families]
        if family_pool:
            chosen_explore.append(str(rng.choice(family_pool)))
    if len(chosen_explore) < explore_n:
        # UCB-style fallback: least-tried family.
        fallback = _least_tried_action(pool, family_counts, rng)
        if fallback is not None:
            chosen_explore.append(fallback)
    for action in chosen_explore[:explore_n]:
        out.append(Candidate(slot_role="smart_explore", action=action))

    # ----- uniform fillers + any remaining slots --------------------------
    uniform_n = slots.get("uniform", 0)
    needed = uniform_n + (cfg.candidates_per_tournament - len(out) - uniform_n)
    for _ in range(needed):
        if not pool:
            break
        out.append(Candidate(slot_role="uniform", action=str(rng.choice(pool))))

    # Safety: truncate or pad to K exactly.
    out = out[: cfg.candidates_per_tournament]
    while len(out) < cfg.candidates_per_tournament and pool:
        out.append(Candidate(slot_role="uniform", action=str(rng.choice(pool))))

    return out
