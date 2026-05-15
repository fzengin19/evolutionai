"""Faz 14 — A5 Triage end-to-end integration tests.

Three guarantees the user-facing path must hold:
  1. **Backwards-compat** — V0 (triage off) takes the unmodified single-stage
     path; no triage_log file appears.
  2. **Hard-veto exclusion** — a stage-1 candidate that probes with
     `grad_explode`/`invalid_action` is excluded from the stage-2 slate.
  3. **End-to-end** — V1 (triage on) writes a `triage_log.jsonl` with
     stage1_candidates rows; the stage-2 slate is `[no_op] + survivors` so
     `evaluate_tournament`'s no_op invariant holds.

To keep tests fast we monkeypatch `run_probe` inside `mind.evolution.triage`
so probes return canned dicts instead of doing real training. Stage-2 still
goes through the real `run_tournament` and `evaluate_tournament` codepaths
(we don't monkeypatch the orchestrator's probe — that's load-bearing).
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from mind.config import SELECTION_SMOKE, SELECTION_FULL, SelectionConfig, TriageConfig
from mind.evolution.orchestrator import run_tournament
from mind.evolution.triage import run_triaged_tournament
from mind.model.mind_model import MindModel
from mind.training.optimizer import build_optimizer


class _InMemoryCorpus:
    def __init__(self, vocab_size: int = 64, seed: int = 0) -> None:
        self.vocab_size = vocab_size
        self.rng = np.random.default_rng(seed)
        self.tokens = self.rng.integers(0, vocab_size, size=(8192,), dtype=np.int64)

    def random_batch(self, batch_size: int, rng: np.random.Generator | None = None):
        rng = rng or self.rng
        seq_len = 16
        starts = rng.integers(0, len(self.tokens) - seq_len - 1, size=batch_size)
        idx = starts[:, None] + np.arange(seq_len + 1)[None, :]
        chunk = self.tokens[idx]
        return chunk[:, :-1], chunk[:, 1:]


def _tiny_model():
    return MindModel(
        vocab_size=64, dim=16, n_layers=2, n_heads=2, head_dim=8, ffn_mult=2,
        max_seq_len=32, tied_embeddings=True,
    )


def _shrunken_cfg(triage_enabled: bool, stage1_n: int = 5, top_k: int = 2) -> SelectionConfig:
    """SELECTION_SMOKE further shrunk for CPU tests, triage toggled."""
    return replace(
        SELECTION_SMOKE,
        probe_steps=4,
        probe_eval_count=2,
        eval_tail_window=2,
        candidates_per_tournament=top_k + 1,   # no_op + survivors
        slots=(("no_op", 1), ("survivor", top_k)),
        sig_margin_floor=0.01,
        pareto_min_wins=1,
        use_bootstrap_ci_gate=False,
        triage=TriageConfig(
            enabled=triage_enabled,
            stage1_candidates=stage1_n,
            stage1_probe_steps=4,
            top_k_survivors=top_k,
        ),
    )


@pytest.fixture
def buckets():
    return {
        "bucket_a": _InMemoryCorpus(vocab_size=64, seed=2),
        "bucket_b": _InMemoryCorpus(vocab_size=64, seed=3),
    }


@pytest.fixture
def train_corpus():
    return _InMemoryCorpus(vocab_size=64, seed=1)


# ---------- 1. Backwards-compat ----------

def test_triage_off_path_is_unchanged_single_stage(tmp_path: Path, buckets, train_corpus):
    """SELECTION_FULL → run_tournament is called directly, no triage_log written."""
    torch.manual_seed(0)
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    cfg = _shrunken_cfg(triage_enabled=False)
    arena_path = tmp_path / "arena.jsonl"
    triage_path = tmp_path / "triage_log.jsonl"

    outcome = run_tournament(
        model, train_corpus, buckets, optim, scaler=None,
        tournament_id=0,
        pre_event_val_loss=10.0,
        pre_event_bucket_loss={"bucket_a": 10.0, "bucket_b": 10.0},
        arena_log_path=arena_path,
        cfg=cfg,
        probe_kwargs={"probe_steps": 4, "batch_size": 4, "seq_len": 8, "val_batches": 1, "use_amp": False},
    )
    # Standard arena log emitted; no triage log.
    assert arena_path.exists()
    assert not triage_path.exists()
    assert len(outcome.candidates) == cfg.candidates_per_tournament
    assert outcome.candidates[0].is_no_op


# ---------- 2. Hard-veto stage-1 exclusion ----------

def test_stage1_hard_veto_excludes_action_from_stage2(monkeypatch, tmp_path: Path, buckets, train_corpus):
    """An action that vetoes with grad_explode in stage-1 must NOT reach stage-2.

    Strategy: monkeypatch `run_probe` inside the triage module to return a
    canned dict with `grad_explode` for one chosen action, and clean records
    for the rest. After triage runs, scan the stage-2 candidate list from the
    arena_log to assert exclusion.
    """
    torch.manual_seed(0)
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    cfg = _shrunken_cfg(triage_enabled=True, stage1_n=5, top_k=3)
    arena_path = tmp_path / "arena.jsonl"
    triage_path = tmp_path / "triage_log.jsonl"

    poisoned_action: dict[str, str | None] = {"value": None}
    real_run_probe = __import__("mind.evolution.probe", fromlist=["run_probe"]).run_probe

    def _patched_probe(model_arg, train_corpus_arg, buckets_arg, **kw):
        # First stage-1 call: poison whichever action came in; subsequent
        # stage-1 calls (kw["probe_steps"] == 4) → clean canned record.
        # Stage-2 calls go through to the real probe so the evaluator works.
        probe_steps = kw.get("probe_steps", 0)
        if probe_steps == cfg.triage.stage1_probe_steps:
            # We're in stage-1. Use the masked_block's parent-action via
            # the masked_block arg presence; orchestrator's no_op call goes
            # through the real probe path at stage-2 only.
            # First call here = first stage-1 cand → poison it.
            if poisoned_action["value"] is None:
                # Capture via masked_block.action: stage-1 caller sets probe
                # arg with masked_block — we look at attached attribute later.
                # Simpler: poison the FIRST stage-1 probe regardless of action;
                # we'll capture which action it was via a side-channel below.
                poisoned_action["value"] = "<first>"
                return {
                    "veto_reason": "grad_explode",
                    "bucket_val_loss": {},
                    "loss_eval_pts": [],
                    "grad_norm_history": [],
                    "param_delta_M": 0.0,
                    "probe_wall_clock_sec": 0.0,
                }
            # Clean stage-1 probes: monotonically improving losses for ranking.
            return {
                "veto_reason": None,
                "bucket_val_loss": {"bucket_a": 5.0, "bucket_b": 5.0},
                "loss_eval_pts": [9.0, 7.0, 5.0],
                "grad_norm_history": [1.0, 1.0, 1.0],
                "param_delta_M": 0.0,
                "probe_wall_clock_sec": 0.01,
            }
        # Stage-2 — let the real probe run on the survivor.
        return real_run_probe(model_arg, train_corpus_arg, buckets_arg, **kw)

    import mind.evolution.triage as triage_mod
    monkeypatch.setattr(triage_mod, "run_probe", _patched_probe)

    # We also need to know which action got poisoned. Wrap apply_mutation
    # so we capture the action of the first call.
    real_apply = triage_mod.apply_mutation
    first_action: dict[str, str | None] = {"value": None}

    def _capturing_apply(model_arg, action):
        if first_action["value"] is None:
            first_action["value"] = action
        return real_apply(model_arg, action)

    monkeypatch.setattr(triage_mod, "apply_mutation", _capturing_apply)

    run_triaged_tournament(
        model, train_corpus, buckets, optim, scaler=None,
        tournament_id=0,
        pre_event_val_loss=10.0,
        pre_event_bucket_loss={"bucket_a": 10.0, "bucket_b": 10.0},
        arena_log_path=arena_path,
        triage_log_path=triage_path,
        rng_seed=0,
        cfg=cfg,
        probe_kwargs={"probe_steps": 4, "batch_size": 4, "seq_len": 8, "val_batches": 1, "use_amp": False},
    )

    # Triage log has stage1_n originals + 1 re-roll replacement (grad_explode
    # is a reroll-trigger reason). Re-roll mechanism added in Faz 14.G.
    assert triage_path.exists()
    triage_rows = [json.loads(line) for line in triage_path.read_text().splitlines()]
    assert len(triage_rows) == cfg.triage.stage1_candidates + 1

    # The poisoned action appears in triage_log with grad_explode, slot_role
    # was rewritten to triage_reroll_failed at recording time.
    poisoned = first_action["value"]
    assert poisoned is not None
    matching = [r for r in triage_rows if r["action"] == poisoned]
    assert len(matching) == 1
    assert matching[0]["veto_reason"] == "grad_explode"
    assert matching[0]["survived_to_stage2"] is False
    assert matching[0]["slot_role"] == "triage_reroll_failed"

    # Stage-2 arena log doesn't contain the poisoned action either.
    arena_rows = [json.loads(line) for line in arena_path.read_text().splitlines()]
    stage2_actions = [r["action"] for r in arena_rows if r["action"] is not None]
    assert poisoned not in stage2_actions


# ---------- 3. End-to-end V1 ----------

def test_triage_v1_writes_log_and_preserves_no_op_invariant(monkeypatch, tmp_path: Path, buckets, train_corpus):
    """V1 path runs both stages; stage-2 arena log has no_op at index 0 + survivors."""
    torch.manual_seed(0)
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    cfg = _shrunken_cfg(triage_enabled=True, stage1_n=4, top_k=2)
    arena_path = tmp_path / "arena.jsonl"
    triage_path = tmp_path / "triage_log.jsonl"

    real_run_probe = __import__("mind.evolution.probe", fromlist=["run_probe"]).run_probe

    def _fast_stage1_probe(model_arg, train_corpus_arg, buckets_arg, **kw):
        if kw.get("probe_steps") == cfg.triage.stage1_probe_steps:
            return {
                "veto_reason": None,
                "bucket_val_loss": {"bucket_a": 5.0, "bucket_b": 5.0},
                "loss_eval_pts": [9.0, 7.0, 5.0],
                "grad_norm_history": [1.0],
                "param_delta_M": 0.0,
                "probe_wall_clock_sec": 0.01,
            }
        return real_run_probe(model_arg, train_corpus_arg, buckets_arg, **kw)

    import mind.evolution.triage as triage_mod
    monkeypatch.setattr(triage_mod, "run_probe", _fast_stage1_probe)

    outcome = run_triaged_tournament(
        model, train_corpus, buckets, optim, scaler=None,
        tournament_id=42,
        pre_event_val_loss=10.0,
        pre_event_bucket_loss={"bucket_a": 10.0, "bucket_b": 10.0},
        arena_log_path=arena_path,
        triage_log_path=triage_path,
        rng_seed=0,
        cfg=cfg,
        probe_kwargs={"probe_steps": 4, "batch_size": 4, "seq_len": 8, "val_batches": 1, "use_amp": False},
    )

    # Triage log has stage1 rows.
    assert triage_path.exists()
    rows = [json.loads(line) for line in triage_path.read_text().splitlines()]
    assert len(rows) == cfg.triage.stage1_candidates
    assert all(r["stage"] == 1 for r in rows)
    n_survived = sum(1 for r in rows if r["survived_to_stage2"])
    assert n_survived == cfg.triage.top_k_survivors

    # Stage-2 invariant: no_op at index 0 + top_k survivors.
    assert outcome.candidates[0].is_no_op
    assert len(outcome.candidates) == cfg.triage.top_k_survivors + 1
    survivor_actions = {c.action for c in outcome.candidates[1:]}
    triage_survivors = {r["action"] for r in rows if r["survived_to_stage2"]}
    assert survivor_actions == triage_survivors


# ---------- 4. Degenerate: stage1_n == top_k ----------

def test_triage_degenerate_when_stage1_equals_top_k(monkeypatch, tmp_path: Path, buckets, train_corpus):
    """If stage-1 N == top_k, every stage-1 candidate survives.

    This is the equivalence regime — triage degenerates into "uniform sample
    N actions, pass them all to stage-2" — with no hard vetoes, the stage-2
    slate is exactly [no_op] + the N stage-1 candidates.
    """
    torch.manual_seed(0)
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    cfg = _shrunken_cfg(triage_enabled=True, stage1_n=3, top_k=3)
    triage_path = tmp_path / "triage_log.jsonl"

    real_run_probe = __import__("mind.evolution.probe", fromlist=["run_probe"]).run_probe

    def _no_veto_probe(model_arg, train_corpus_arg, buckets_arg, **kw):
        if kw.get("probe_steps") == cfg.triage.stage1_probe_steps:
            return {
                "veto_reason": None,
                "bucket_val_loss": {"bucket_a": 5.0, "bucket_b": 5.0},
                "loss_eval_pts": [9.0, 7.0, 5.0],
                "grad_norm_history": [1.0],
                "param_delta_M": 0.0,
                "probe_wall_clock_sec": 0.01,
            }
        return real_run_probe(model_arg, train_corpus_arg, buckets_arg, **kw)

    import mind.evolution.triage as triage_mod
    monkeypatch.setattr(triage_mod, "run_probe", _no_veto_probe)

    outcome = run_triaged_tournament(
        model, train_corpus, buckets, optim, scaler=None,
        tournament_id=0,
        pre_event_val_loss=10.0,
        pre_event_bucket_loss={"bucket_a": 10.0, "bucket_b": 10.0},
        arena_log_path=tmp_path / "arena.jsonl",
        triage_log_path=triage_path,
        rng_seed=0,
        cfg=cfg,
        probe_kwargs={"probe_steps": 4, "batch_size": 4, "seq_len": 8, "val_batches": 1, "use_amp": False},
    )

    rows = [json.loads(line) for line in triage_path.read_text().splitlines()]
    assert len(rows) == 3
    assert all(r["survived_to_stage2"] for r in rows)
    # Stage-2: no_op + all 3 stage-1 candidates.
    assert len(outcome.candidates) == 4
    assert outcome.candidates[0].is_no_op
    triage_actions = {r["action"] for r in rows}
    stage2_survivors = {c.action for c in outcome.candidates[1:]}
    assert stage2_survivors == triage_actions


# ---------- 5. Near-miss family bias (Faz 14.F) ----------

def test_triaged_tournament_passes_arena_recent_rows_to_sampler(
    monkeypatch, tmp_path: Path, buckets, train_corpus,
):
    """Faz 14.F — when arena_log has a near-miss, run_triaged_tournament must
    forward `recent_rows` + `family_bias_n` to sample_candidates_for_triage so
    the family gets the reserved slots.

    Strategy: pre-write an arena_log with a near-miss row, then monkeypatch
    `sample_candidates_for_triage` to capture its kwargs. Assert (a) recent_rows
    matches the arena file content, (b) family_bias_n matches cfg.triage.
    """
    torch.manual_seed(0)
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    cfg = _shrunken_cfg(triage_enabled=True, stage1_n=5, top_k=2)
    # Override the bias defaults from V0's TriageConfig (which _shrunken_cfg
    # inherits) so the test exercises non-default values too.
    cfg = replace(cfg, triage=replace(
        cfg.triage, near_miss_family_bias_n=3, near_miss_lookback=2,
    ))

    arena_path = tmp_path / "arena.jsonl"
    triage_path = tmp_path / "triage_log.jsonl"

    # Pre-seed arena_log with one tournament containing a near-miss.
    near_miss_action = "width:1.h_dim.h64_to_h96"
    seed_rows = [
        {"tournament_id": 7, "cand_idx": 0, "action": None,
         "composite_score": 0.1, "is_winner": False},
        {"tournament_id": 7, "cand_idx": 1, "action": near_miss_action,
         "composite_score": 0.5, "is_winner": False},
        {"tournament_id": 7, "cand_idx": 2, "action": "micro:0.lr.to_3e-4",
         "composite_score": 0.6, "is_winner": True},
    ]
    arena_path.write_text("\n".join(json.dumps(r) for r in seed_rows) + "\n")

    captured: dict = {}
    import mind.evolution.triage as triage_mod
    real_sampler = triage_mod.sample_candidates_for_triage

    def _capturing_sampler(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return real_sampler(*args, **kwargs)

    monkeypatch.setattr(triage_mod, "sample_candidates_for_triage", _capturing_sampler)

    # Short-circuit the probes so the test stays fast and doesn't depend on
    # the action space actually containing `width:1.h_dim.h64_to_h96`.
    real_run_probe = __import__("mind.evolution.probe", fromlist=["run_probe"]).run_probe

    def _fast_probe(m, t, b, **kw):
        if kw.get("probe_steps") == cfg.triage.stage1_probe_steps:
            return {
                "veto_reason": None,
                "bucket_val_loss": {"bucket_a": 5.0, "bucket_b": 5.0},
                "loss_eval_pts": [9.0, 7.0, 5.0],
                "grad_norm_history": [1.0],
                "param_delta_M": 0.0,
                "probe_wall_clock_sec": 0.01,
            }
        return real_run_probe(m, t, b, **kw)

    monkeypatch.setattr(triage_mod, "run_probe", _fast_probe)

    run_triaged_tournament(
        model, train_corpus, buckets, optim, scaler=None,
        tournament_id=0,
        pre_event_val_loss=10.0,
        pre_event_bucket_loss={"bucket_a": 10.0, "bucket_b": 10.0},
        arena_log_path=arena_path,
        triage_log_path=triage_path,
        rng_seed=0,
        cfg=cfg,
        probe_kwargs={"probe_steps": 4, "batch_size": 4, "seq_len": 8, "val_batches": 1, "use_amp": False},
    )

    # Sampler was called with the right bias params.
    kw = captured["kwargs"]
    assert kw["family_bias_n"] == 3
    rows = kw["recent_rows"]
    assert rows is not None
    actions_in_rows = {r.get("action") for r in rows}
    assert near_miss_action in actions_in_rows


def test_triaged_tournament_no_arena_log_yields_empty_recent_rows(
    monkeypatch, tmp_path: Path, buckets, train_corpus,
):
    """Cold start (no arena_log file yet) → recent_rows is empty list, bias
    naturally disables itself (no near-miss → uniform sampling)."""
    torch.manual_seed(0)
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    cfg = _shrunken_cfg(triage_enabled=True, stage1_n=3, top_k=2)

    captured: dict = {}
    import mind.evolution.triage as triage_mod
    real_sampler = triage_mod.sample_candidates_for_triage

    def _capturing_sampler(*args, **kwargs):
        captured["kwargs"] = kwargs
        return real_sampler(*args, **kwargs)

    monkeypatch.setattr(triage_mod, "sample_candidates_for_triage", _capturing_sampler)

    real_run_probe = __import__("mind.evolution.probe", fromlist=["run_probe"]).run_probe

    def _fast_probe(m, t, b, **kw):
        if kw.get("probe_steps") == cfg.triage.stage1_probe_steps:
            return {
                "veto_reason": None,
                "bucket_val_loss": {"bucket_a": 5.0, "bucket_b": 5.0},
                "loss_eval_pts": [9.0, 7.0, 5.0],
                "grad_norm_history": [1.0],
                "param_delta_M": 0.0,
                "probe_wall_clock_sec": 0.01,
            }
        return real_run_probe(m, t, b, **kw)

    monkeypatch.setattr(triage_mod, "run_probe", _fast_probe)

    run_triaged_tournament(
        model, train_corpus, buckets, optim, scaler=None,
        tournament_id=0,
        pre_event_val_loss=10.0,
        pre_event_bucket_loss={"bucket_a": 10.0, "bucket_b": 10.0},
        arena_log_path=tmp_path / "missing_arena.jsonl",  # does not exist
        triage_log_path=tmp_path / "triage_log.jsonl",
        rng_seed=0,
        cfg=cfg,
        probe_kwargs={"probe_steps": 4, "batch_size": 4, "seq_len": 8, "val_batches": 1, "use_amp": False},
    )

    assert captured["kwargs"]["recent_rows"] == []


# ---------- 6. Re-roll (instant replacement on NaN/grad_explode) ----------

def test_triage_reroll_replaces_nan_slots_within_budget(monkeypatch, tmp_path: Path, buckets, train_corpus):
    """First N stage-1 probes yield nan_or_inf → re-roll draws N replacements
    from the pool minus micro-blacklist; failed probes are still logged with
    slot_role="triage_reroll_failed" for post-hoc analysis."""
    torch.manual_seed(0)
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    cfg = _shrunken_cfg(triage_enabled=True, stage1_n=5, top_k=2)
    # Big enough budget for the 2 NaN slots in this test.
    cfg = replace(cfg, triage=replace(cfg.triage, reroll_budget=5))
    arena_path = tmp_path / "arena.jsonl"
    triage_path = tmp_path / "triage_log.jsonl"

    real_run_probe = __import__("mind.evolution.probe", fromlist=["run_probe"]).run_probe
    state = {"poison_remaining": 2}

    def _poison_first_n_then_clean(m, t, b, **kw):
        if kw.get("probe_steps") == cfg.triage.stage1_probe_steps:
            if state["poison_remaining"] > 0:
                state["poison_remaining"] -= 1
                return {
                    "veto_reason": "nan_or_inf",
                    "bucket_val_loss": {},
                    "loss_eval_pts": [],
                    "grad_norm_history": [],
                    "param_delta_M": 0.0,
                    "probe_wall_clock_sec": 0.05,
                }
            return {
                "veto_reason": None,
                "bucket_val_loss": {"bucket_a": 5.0, "bucket_b": 5.0},
                "loss_eval_pts": [9.0, 7.0, 5.0],
                "grad_norm_history": [1.0],
                "param_delta_M": 0.0,
                "probe_wall_clock_sec": 0.01,
            }
        return real_run_probe(m, t, b, **kw)

    import mind.evolution.triage as triage_mod
    monkeypatch.setattr(triage_mod, "run_probe", _poison_first_n_then_clean)

    run_triaged_tournament(
        model, train_corpus, buckets, optim, scaler=None,
        tournament_id=0,
        pre_event_val_loss=10.0,
        pre_event_bucket_loss={"bucket_a": 10.0, "bucket_b": 10.0},
        arena_log_path=arena_path,
        triage_log_path=triage_path,
        rng_seed=0,
        cfg=cfg,
        probe_kwargs={"probe_steps": 4, "batch_size": 4, "seq_len": 8, "val_batches": 1, "use_amp": False},
    )

    rows = [json.loads(line) for line in triage_path.read_text().splitlines()]
    # 5 originals + 2 re-roll replacements = 7 total rows.
    assert len(rows) == cfg.triage.stage1_candidates + 2
    failed = [r for r in rows if r["slot_role"] == "triage_reroll_failed"]
    rerolled = [r for r in rows if r["slot_role"] == "triage_reroll"]
    clean_original = [r for r in rows if r["slot_role"] == "triage"]
    assert len(failed) == 2
    assert len(rerolled) == 2
    assert len(clean_original) == 3
    # Mikro-blacklist: a failed action cannot reappear as a re-roll replacement.
    failed_actions = {r["action"] for r in failed}
    rerolled_actions = {r["action"] for r in rerolled}
    assert failed_actions.isdisjoint(rerolled_actions)
    # Failed rows carry the veto_reason; survived_to_stage2 is False.
    for r in failed:
        assert r["veto_reason"] == "nan_or_inf"
        assert r["survived_to_stage2"] is False


def test_triage_reroll_budget_zero_leaves_slot_vetoed(monkeypatch, tmp_path: Path, buckets, train_corpus):
    """reroll_budget=0 → NaN slot stays as a normal vetoed `triage` row (legacy behavior)."""
    torch.manual_seed(0)
    model = _tiny_model()
    optim = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    cfg = _shrunken_cfg(triage_enabled=True, stage1_n=5, top_k=2)
    cfg = replace(cfg, triage=replace(cfg.triage, reroll_budget=0))
    arena_path = tmp_path / "arena.jsonl"
    triage_path = tmp_path / "triage_log.jsonl"

    real_run_probe = __import__("mind.evolution.probe", fromlist=["run_probe"]).run_probe
    state = {"poison_remaining": 2}

    def _poison_first_n_then_clean(m, t, b, **kw):
        if kw.get("probe_steps") == cfg.triage.stage1_probe_steps:
            if state["poison_remaining"] > 0:
                state["poison_remaining"] -= 1
                return {
                    "veto_reason": "nan_or_inf", "bucket_val_loss": {},
                    "loss_eval_pts": [], "grad_norm_history": [],
                    "param_delta_M": 0.0, "probe_wall_clock_sec": 0.05,
                }
            return {
                "veto_reason": None,
                "bucket_val_loss": {"bucket_a": 5.0, "bucket_b": 5.0},
                "loss_eval_pts": [9.0, 7.0, 5.0], "grad_norm_history": [1.0],
                "param_delta_M": 0.0, "probe_wall_clock_sec": 0.01,
            }
        return real_run_probe(m, t, b, **kw)

    import mind.evolution.triage as triage_mod
    monkeypatch.setattr(triage_mod, "run_probe", _poison_first_n_then_clean)

    run_triaged_tournament(
        model, train_corpus, buckets, optim, scaler=None,
        tournament_id=0,
        pre_event_val_loss=10.0,
        pre_event_bucket_loss={"bucket_a": 10.0, "bucket_b": 10.0},
        arena_log_path=arena_path,
        triage_log_path=triage_path,
        rng_seed=0,
        cfg=cfg,
        probe_kwargs={"probe_steps": 4, "batch_size": 4, "seq_len": 8, "val_batches": 1, "use_amp": False},
    )

    rows = [json.loads(line) for line in triage_path.read_text().splitlines()]
    # No re-rolls happened → row count is exactly stage1_candidates.
    assert len(rows) == cfg.triage.stage1_candidates
    assert all(r["slot_role"] == "triage" for r in rows)
    nan_rows = [r for r in rows if r["veto_reason"] == "nan_or_inf"]
    assert len(nan_rows) == 2
    # Hard-vetoed rows don't survive — n_survived == top_k_survivors still
    # holds when there are enough clean candidates (5-2=3 clean ≥ top_k=2).
    n_survived = sum(1 for r in rows if r["survived_to_stage2"])
    assert n_survived == cfg.triage.top_k_survivors
