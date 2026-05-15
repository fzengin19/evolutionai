"""Faz 14 — A5 Triage unit tests.

Covers:
  - TriageConfig default budget arithmetic (no surprise numbers)
  - sample_candidates_for_triage uniform breadth + blacklist + size capping
  - select_survivors top-K by tail-loss mean
  - Hard-veto exclusion (probe-time vetoes + invalid_action)
"""
from __future__ import annotations

import numpy as np
import pytest

from mind.config import SELECTION_FULL, SELECTION_SMOKE, TriageConfig
from mind.evolution.sampling import Candidate, sample_candidates_for_triage
from mind.evolution.triage import (
    _action_family,
    _draw_replacement_action,
    _is_hard_veto,
    _is_reroll_trigger,
    select_survivors,
)


# ---------- TriageConfig defaults ----------

def test_triage_enabled_by_default():
    """Faz 14: triage is the default — every tournament is two-stage."""
    assert SELECTION_FULL.triage.enabled is True


def test_triage_stage2_width_matches_single_stage_width():
    """Stage-2 slate (no_op + survivors) keeps the historic 5-wide shape."""
    assert SELECTION_FULL.triage.top_k_survivors + 1 == SELECTION_FULL.candidates_per_tournament


def test_triage_config_default_budget_shape():
    """Defaults reflect the documented 50×100 stage-1 / 5×600 stage-2 plan."""
    cfg = TriageConfig()
    assert cfg.enabled is True
    assert cfg.stage1_candidates == 50
    assert cfg.stage1_probe_steps == 100
    # 30 → 40 → 100: depth-family had 0/50 stage-2 survival at 40 steps.
    # Iterated-dynamics readaptation needs ~70 post-ramp steps to be fair.
    assert cfg.top_k_survivors == 4
    assert cfg.triage_log_filename == "triage_log.jsonl"
    # Positive feedback is disabled by default; Stage-1 stays broad/uniform.
    assert cfg.near_miss_family_bias_n == 0
    assert cfg.near_miss_lookback == 2
    # Re-roll defaults — OOM intentionally excluded.
    assert cfg.reroll_budget == 20
    assert cfg.reroll_veto_reasons == ("nan_or_inf", "grad_explode", "invalid_action")
    assert cfg.empty_cache_after_reroll_veto is True


# ---------- sample_candidates_for_triage ----------

def test_triage_sampler_returns_n_unique_actions_from_pool():
    pool = [f"atom:0.act.{i}" for i in range(20)]
    rng = np.random.default_rng(7)
    cands = sample_candidates_for_triage(pool, n=8, rng=rng)
    assert len(cands) == 8
    assert all(isinstance(c, Candidate) for c in cands)
    assert all(c.slot_role == "triage" for c in cands)
    # No replacement — every action distinct.
    assert len({c.action for c in cands}) == 8
    # All from pool.
    assert all(c.action in pool for c in cands)


def test_triage_sampler_caps_at_pool_size():
    """N > |pool| → returns all of pool, no error, no None."""
    pool = ["a", "b", "c"]
    cands = sample_candidates_for_triage(pool, n=30, rng=np.random.default_rng(0))
    assert len(cands) == 3
    assert {c.action for c in cands} == {"a", "b", "c"}


def test_triage_sampler_respects_blacklist():
    pool = [f"act_{i}" for i in range(10)]
    blacklist = {"act_3", "act_7"}
    cands = sample_candidates_for_triage(pool, n=10, rng=np.random.default_rng(0), blacklist=blacklist)
    actions = {c.action for c in cands}
    assert actions.isdisjoint(blacklist)
    assert len(cands) == len(pool) - len(blacklist)


def test_triage_sampler_empty_pool_returns_empty_list():
    cands = sample_candidates_for_triage([], n=5, rng=np.random.default_rng(0))
    assert cands == []


def test_triage_sampler_deterministic_under_same_rng():
    pool = [f"act_{i}" for i in range(20)]
    a = sample_candidates_for_triage(pool, n=5, rng=np.random.default_rng(123))
    b = sample_candidates_for_triage(pool, n=5, rng=np.random.default_rng(123))
    assert [c.action for c in a] == [c.action for c in b]


# ---------- Near-miss family bias (Faz 14.F) ----------

def _mk_arena_row(tournament_id: int, action: str | None, composite_score: float, is_winner: bool) -> dict:
    return {
        "tournament_id": tournament_id,
        "action": action,
        "composite_score": composite_score,
        "is_winner": is_winner,
    }


def test_triage_sampler_biases_toward_near_miss_family():
    """Recent near-miss in family X → family X over-represented in stage-1 slate."""
    pool = (
        [f"width:1.h_dim.h64_to_h{n}" for n in (96, 112, 128, 144, 160, 176)]  # 6 in family width.h_dim
        + [f"atom:{i}.h_dim.h64_to_h128" for i in range(2, 10)]                  # 8 misc
        + [f"micro:{i}.lr.to_3e-4" for i in range(10)]                           # 10 misc
    )
    # Near-miss in tournament 1: a width.h_dim action beat no_op but didn't win.
    recent_rows = [
        _mk_arena_row(1, None, 0.0, False),                            # no_op
        _mk_arena_row(1, "width:1.h_dim.h64_to_h96", 0.4, False),      # near-miss
        _mk_arena_row(1, "micro:0.lr.to_3e-4", 0.5, True),             # winner
    ]
    cands = sample_candidates_for_triage(
        pool, n=20, rng=np.random.default_rng(42),
        recent_rows=recent_rows, family_bias_n=5,
    )
    actions = [c.action for c in cands]
    assert len(cands) == 20
    # The width.h_dim family (size 6) should have ≥5 representatives — the
    # bias reserves 5 slots from family_pool. Uniform fill could add more by
    # luck but never fewer.
    fam_count = sum(1 for a in actions if a.startswith("width:") and "h_dim" in a)
    assert fam_count >= 5


def test_triage_sampler_does_not_exclude_exact_near_miss():
    """The near-miss action itself is in family_pool — it may be picked at
    its uniform share (user directive: do NOT exclude it)."""
    # Family pool is exactly 1: the near-miss itself. With family_bias_n=1,
    # the only choice is the near-miss → it MUST be picked.
    pool = ["width:1.h_dim.h64_to_h96"] + [f"micro:{i}.lr.to_3e-4" for i in range(20)]
    recent_rows = [
        _mk_arena_row(1, None, 0.0, False),
        _mk_arena_row(1, "width:1.h_dim.h64_to_h96", 0.4, False),
        _mk_arena_row(1, "micro:0.lr.to_3e-4", 0.5, True),
    ]
    cands = sample_candidates_for_triage(
        pool, n=10, rng=np.random.default_rng(0),
        recent_rows=recent_rows, family_bias_n=1,
    )
    actions = {c.action for c in cands}
    assert "width:1.h_dim.h64_to_h96" in actions


def test_triage_sampler_no_bias_when_no_near_miss():
    """No near-miss in recent_rows → pure uniform sampling (backwards compat)."""
    pool = [f"act_{i}" for i in range(20)]
    # All winners, no near-misses (no row where action!=None, is_winner=False,
    # composite > no_op composite).
    recent_rows = [
        _mk_arena_row(1, None, 0.5, False),    # no_op composite = 0.5
        _mk_arena_row(1, "act_0", 0.3, True),  # winner but BELOW no_op → not near-miss
    ]
    # With family_bias_n=5 but no near-miss, should match pure uniform.
    a = sample_candidates_for_triage(
        pool, n=10, rng=np.random.default_rng(7),
        recent_rows=recent_rows, family_bias_n=5,
    )
    b = sample_candidates_for_triage(pool, n=10, rng=np.random.default_rng(7))
    assert [c.action for c in a] == [c.action for c in b]


def test_triage_sampler_bias_capped_at_family_pool_size():
    """family_bias_n > |family_pool| → only |family_pool| picked from family."""
    pool = [
        "width:1.h_dim.h64_to_h96",   # only family member in pool
        *[f"micro:{i}.lr.to_3e-4" for i in range(20)],
    ]
    recent_rows = [
        _mk_arena_row(1, None, 0.0, False),
        _mk_arena_row(1, "width:1.h_dim.h64_to_h96", 0.4, False),
        _mk_arena_row(1, "micro:0.lr.to_3e-4", 0.5, True),
    ]
    cands = sample_candidates_for_triage(
        pool, n=10, rng=np.random.default_rng(0),
        recent_rows=recent_rows, family_bias_n=5,  # family only has 1 member
    )
    assert len(cands) == 10
    # No duplicates — bias didn't oversample the lone family member.
    assert len({c.action for c in cands}) == 10


def test_triage_sampler_family_bias_n_zero_is_pure_uniform():
    """family_bias_n=0 → no bias even if near-misses exist (escape hatch)."""
    pool = [f"act_{i}" for i in range(20)]
    recent_rows = [
        _mk_arena_row(1, None, 0.0, False),
        _mk_arena_row(1, "act_0", 0.5, False),
        _mk_arena_row(1, "act_1", 0.6, True),
    ]
    a = sample_candidates_for_triage(
        pool, n=10, rng=np.random.default_rng(7),
        recent_rows=recent_rows, family_bias_n=0,
    )
    b = sample_candidates_for_triage(pool, n=10, rng=np.random.default_rng(7))
    assert [c.action for c in a] == [c.action for c in b]


# ---------- Hard-veto classification ----------

@pytest.mark.parametrize("reason", ["nan_or_inf", "oom", "grad_explode"])
def test_is_hard_veto_true_for_probe_time_vetoes(reason):
    assert _is_hard_veto(reason) is True


def test_is_hard_veto_true_for_invalid_action_prefix():
    assert _is_hard_veto("invalid_action: ValueError") is True
    assert _is_hard_veto("invalid_action: KeyError") is True


@pytest.mark.parametrize("reason", [None, "regression", "bucket_worst", "train_val_gap"])
def test_is_hard_veto_false_for_soft_or_no_veto(reason):
    """Soft post-probe vetoes don't apply at stage-1 — too noisy at 30 steps."""
    assert _is_hard_veto(reason) is False


# ---------- select_survivors ----------

def _mk_record(action: str, eval_pts: list[float], veto: str | None = None) -> tuple[Candidate, dict]:
    return (
        Candidate(slot_role="triage", action=action),
        {"action": action, "veto_reason": veto, "loss_eval_pts": eval_pts},
    )


def test_select_survivors_picks_top_k_by_tail_mean():
    """Lower tail-mean loss = better. Top-3 of 5 picked."""
    records = [
        _mk_record("a", [10.0, 9.0, 8.0]),   # tail mean (last 2) = 8.5
        _mk_record("b", [9.0, 8.0, 7.0]),    # = 7.5
        _mk_record("c", [12.0, 11.0, 10.0]), # = 10.5
        _mk_record("d", [6.0, 5.5, 5.0]),    # = 5.25  ← best
        _mk_record("e", [9.5, 9.0, 8.5]),    # = 8.75
    ]
    survivors = select_survivors(records, top_k=3, eval_tail_window=2)
    actions = [c.action for c in survivors]
    assert actions == ["d", "b", "a"]


def test_select_survivors_excludes_hard_vetoes():
    """`grad_explode` and `invalid_action: *` candidates never survive."""
    records = [
        _mk_record("a", [5.0, 4.0], veto="grad_explode"),         # excluded
        _mk_record("b", [10.0, 9.0]),                              # survives
        _mk_record("c", [3.0, 2.5], veto="invalid_action: KeyError"),  # excluded
        _mk_record("d", [8.0, 7.0]),                               # survives
    ]
    survivors = select_survivors(records, top_k=3, eval_tail_window=2)
    actions = {c.action for c in survivors}
    assert actions == {"b", "d"}


def test_select_survivors_keeps_soft_veto_candidates():
    """Soft post-probe vetoes don't apply at stage-1 — candidate may survive."""
    records = [
        _mk_record("a", [5.0, 4.0], veto="bucket_worst"),  # soft → kept
        _mk_record("b", [10.0, 9.0]),
    ]
    survivors = select_survivors(records, top_k=2, eval_tail_window=2)
    actions = {c.action for c in survivors}
    assert actions == {"a", "b"}


def test_select_survivors_excludes_empty_eval_pts():
    """A probe with no eval points (early veto) loses to anyone with data."""
    records = [
        _mk_record("a", []),               # +inf tail mean → ranked last
        _mk_record("b", [5.0, 4.0, 3.0]),  # well-ranked
    ]
    survivors = select_survivors(records, top_k=1, eval_tail_window=2)
    assert [c.action for c in survivors] == ["b"]


def test_select_survivors_top_k_larger_than_pool_returns_all():
    records = [_mk_record("a", [1.0, 1.0]), _mk_record("b", [2.0, 2.0])]
    survivors = select_survivors(records, top_k=10, eval_tail_window=2)
    assert len(survivors) == 2


def test_select_survivors_stable_tie_break_by_index():
    """Equal tail-mean → earlier candidate wins (insertion order)."""
    records = [
        _mk_record("first", [5.0, 5.0]),
        _mk_record("second", [5.0, 5.0]),
        _mk_record("third", [5.0, 5.0]),
    ]
    survivors = select_survivors(records, top_k=2, eval_tail_window=2)
    assert [c.action for c in survivors] == ["first", "second"]


# ---------- _action_family classifier ----------

@pytest.mark.parametrize("action, expected_family", [
    ("width:0.ffn.h384_to_h512", "width"),
    ("topology:1.none_to_multi_skip", "topology"),
    ("depth_add:after=2", "depth"),
    ("depth_remove:layer=1", "depth"),
    ("dup:layer=3", "depth"),
    ("micro:0.kerple_log_p_init.to_-1", "micro"),
    ("2.ffn.swiglu_to_geglu", "ffn_act"),
    ("1.attention.softmax_to_relu2", "attn_act"),
    ("0.position.kerple_to_nope", "position"),
    ("3.norm.pre_rms_to_sandwich", "norm"),
    ("unknown_prefix:foo", "other"),
    (None, "noop"),
])
def test_action_family_classifier(action, expected_family):
    """Family classifier covers every concrete action shape produced by the
    mutation dispatcher. Keep in sync with enumerate_all_actions."""
    assert _action_family(action) == expected_family


# ---------- Family-quota survivor selection ----------

def test_select_survivors_family_quota_round_robin_diversifies():
    """Round-robin picks best of each family before second-best of any family.

    Pre-fix: pure best-K would pick 4 widths and 0 depth.
    Post-fix: should pick 1 width + 1 topology + 1 depth + 1 attn (best of each).
    """
    records = [
        _mk_record("width:0.ffn.h384_to_h512", [4.50, 4.45, 4.40]),       # best width: tail=4.425
        _mk_record("width:1.ffn.h384_to_h512", [4.55, 4.50, 4.45]),
        _mk_record("width:2.ffn.h384_to_h512", [4.60, 4.55, 4.50]),
        _mk_record("width:3.ffn.h384_to_h512", [4.65, 4.60, 4.55]),       # worst width
        _mk_record("topology:1.none_to_multi_skip", [5.00, 4.85, 4.75]),  # best topology: tail=4.80
        _mk_record("depth_add:after=1", [5.20, 5.05, 4.95]),               # best depth: tail=5.00
        _mk_record("1.attention.softmax_to_relu2", [5.30, 5.20, 5.10]),    # best attn: tail=5.15
    ]
    survivors = select_survivors(records, top_k=4, eval_tail_window=2)
    families = sorted({_action_family(c.action) for c in survivors})
    # 4 distinct families — width can't monopolize anymore.
    assert families == ["attn_act", "depth", "topology", "width"]


def test_select_survivors_falls_back_to_within_family_when_only_one():
    """Only one family present → degrades to best-K within that family."""
    records = [
        _mk_record("width:0.ffn.h384_to_h512", [5.0, 4.5]),  # tail=4.75
        _mk_record("width:1.ffn.h384_to_h512", [4.5, 4.0]),  # tail=4.25  ← best
        _mk_record("width:2.ffn.h384_to_h512", [6.0, 5.5]),  # tail=5.75
    ]
    survivors = select_survivors(records, top_k=2, eval_tail_window=2)
    actions = [c.action for c in survivors]
    # Best two widths, in best-first order.
    assert actions == ["width:1.ffn.h384_to_h512", "width:0.ffn.h384_to_h512"]


def test_select_survivors_picks_best_family_first():
    """Family processing order = best-in-family tail ascending; within pass,
    best families contribute first."""
    records = [
        _mk_record("width:0.ffn.h384_to_h512", [4.0, 4.0]),         # width tail=4.0 (best family)
        _mk_record("topology:1.none_to_multi_skip", [5.0, 5.0]),    # topology tail=5.0
        _mk_record("depth_add:after=1", [6.0, 6.0]),                # depth tail=6.0
    ]
    survivors = select_survivors(records, top_k=2, eval_tail_window=2)
    actions = [c.action for c in survivors]
    # Pass 1: width (best family), topology (next). top_k=2 reached.
    assert actions == ["width:0.ffn.h384_to_h512", "topology:1.none_to_multi_skip"]


def test_select_survivors_second_pass_fills_from_best_family():
    """After 1-per-family in pass 1, pass 2 picks 2nd-best within each family
    in family order. With 2 families × 2 candidates and top_k=4, all picked."""
    records = [
        _mk_record("width:0.ffn.h384_to_h512", [4.0, 4.0]),            # width-best
        _mk_record("width:1.ffn.h384_to_h512", [4.5, 4.5]),            # width-2nd
        _mk_record("topology:1.none_to_multi_skip", [5.0, 5.0]),       # topology-best
        _mk_record("topology:2.none_to_multi_skip", [5.5, 5.5]),       # topology-2nd
    ]
    survivors = select_survivors(records, top_k=4, eval_tail_window=2)
    actions = [c.action for c in survivors]
    # Pass 1: width-best, topology-best. Pass 2: width-2nd, topology-2nd.
    assert actions == [
        "width:0.ffn.h384_to_h512",
        "topology:1.none_to_multi_skip",
        "width:1.ffn.h384_to_h512",
        "topology:2.none_to_multi_skip",
    ]


def test_select_survivors_hard_vetoed_candidate_doesnt_count_for_its_family():
    """A hard-vetoed depth candidate shouldn't reserve a depth slot."""
    records = [
        _mk_record("depth_add:after=1", [3.0, 3.0], veto="grad_explode"),  # excluded
        _mk_record("width:0.ffn.h384_to_h512", [4.0, 4.0]),
        _mk_record("topology:1.none_to_multi_skip", [5.0, 5.0]),
    ]
    survivors = select_survivors(records, top_k=2, eval_tail_window=2)
    families = {_action_family(c.action) for c in survivors}
    # Depth had no surviving candidate → no quota reserved for it.
    assert "depth" not in families
    assert families == {"width", "topology"}


# ---------- Re-roll helpers (stage-1 instant re-roll) ----------

@pytest.mark.parametrize("reason", ["nan_or_inf", "grad_explode", "invalid_action"])
def test_is_reroll_trigger_true_for_listed_reasons(reason):
    """Default config re-rolls on NaN/Inf, grad_explode, and invalid_action."""
    assert _is_reroll_trigger(reason, TriageConfig()) is True


def test_is_reroll_trigger_true_for_invalid_action_prefix():
    """`invalid_action: <ExcType>` should match by prefix."""
    assert _is_reroll_trigger("invalid_action: KeyError", TriageConfig()) is True
    assert _is_reroll_trigger("invalid_action: ValueError", TriageConfig()) is True


def test_is_reroll_trigger_false_for_oom():
    """OOM intentionally excluded — fragmentation already accumulated."""
    assert _is_reroll_trigger("oom", TriageConfig()) is False


@pytest.mark.parametrize("reason", [None, "bucket_worst", "train_val_gap", "regression"])
def test_is_reroll_trigger_false_for_clean_or_soft(reason):
    assert _is_reroll_trigger(reason, TriageConfig()) is False


def test_is_reroll_trigger_respects_custom_config():
    """A config that only includes nan_or_inf shouldn't re-roll on grad_explode."""
    cfg = TriageConfig(reroll_veto_reasons=("nan_or_inf",))
    assert _is_reroll_trigger("nan_or_inf", cfg) is True
    assert _is_reroll_trigger("grad_explode", cfg) is False
    # invalid_action prefix only triggers when "invalid_action" is in the config.
    assert _is_reroll_trigger("invalid_action: KeyError", cfg) is False


def test_draw_replacement_skips_tried():
    """Replacement draw must NOT pick an action already in `tried` (which
    seeds with the entire initial slate — see triage.py advisor-flagged bug
    fix). This is the unit-level guard against double-evaluation."""
    pool = [f"a{i}" for i in range(10)]
    tried = {f"a{i}" for i in range(8)}  # only a8, a9 left
    rng = np.random.default_rng(0)
    picked = _draw_replacement_action(pool, tried, set(), None, rng)
    assert picked in {"a8", "a9"}


def test_draw_replacement_skips_micro_blacklist():
    """Micro-blacklist excludes patlamış genes from this tournament's draws."""
    pool = [f"a{i}" for i in range(10)]
    tried: set[str | None] = set()
    micro_bl = {f"a{i}" for i in range(8)}
    rng = np.random.default_rng(0)
    picked = _draw_replacement_action(pool, tried, micro_bl, None, rng)
    assert picked in {"a8", "a9"}


def test_draw_replacement_skips_persistent_blacklist():
    """Persistent (cross-tournament) blacklist also filtered."""
    pool = ["x", "y", "z"]
    rng = np.random.default_rng(0)
    picked = _draw_replacement_action(pool, set(), set(), {"x", "y"}, rng)
    assert picked == "z"


def test_draw_replacement_returns_none_when_pool_exhausted():
    """All actions tried/blacklisted → None (caller should record veto)."""
    pool = ["a", "b", "c"]
    tried = {"a", "b", "c"}
    rng = np.random.default_rng(0)
    assert _draw_replacement_action(pool, tried, set(), None, rng) is None


def test_draw_replacement_returns_none_for_empty_pool():
    assert _draw_replacement_action([], set(), set(), None, np.random.default_rng(0)) is None


def test_draw_replacement_persistent_blacklist_none_is_ok():
    """`persistent_blacklist=None` should be treated as empty set, not crash."""
    pool = ["a", "b"]
    picked = _draw_replacement_action(pool, set(), set(), None, np.random.default_rng(0))
    assert picked in {"a", "b"}
