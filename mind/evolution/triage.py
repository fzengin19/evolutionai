"""Faz 14 — A5 two-stage triage tournament.

Pipeline:
  1. Capture snapshot once (shared by both stages).
  2. Stage-1: sample N candidates uniformly via `sample_candidates_for_triage`;
     run a cheap probe (cfg.triage.stage1_probe_steps) on each, restoring the
     snapshot between probes.
  3. Pick top-K survivors by tail-loss mean (`loss_eval_pts[-eval_tail_window:]`).
     Hard probe-time vetoes (`nan_or_inf`, `oom`, `grad_explode`) and applicator
     failures (`invalid_action`) exclude a candidate from the survivor pool.
     Soft post-probe vetoes (`bucket_worst`, `train_val_gap`, `regression`) are
     **not** evaluated here — 30-step probes are too noisy for them. They get
     their chance at stage-2 where the full 600-step probe runs.
  4. Stage-2: hand `[no_op] + survivors` to the existing single-stage
     `run_tournament` with `pre_captured_snapshot` (skip re-capture) and
     `candidates_override` (skip re-sampling).

Why this shape — see advisor notes in COMPACT_CONTINUATION_2026-05-12.md §Faz 14:
- Stages share the snapshot so stage-2's `pre_commit_snapshot` semantics still
  point at the genuine pre-tournament model state (watchdog rollback unchanged).
- Stage-2 still has a no_op slot — `evaluate_tournament` indexes records[0]
  for the no_op grad p99 baseline; survivors-only would break the contract.
- `recent_winners` / `family_try_counts` / `blacklist` flow through unchanged.
- Stage-1 records go to a separate `triage_log.jsonl` so the sampler's
  `last_n_tournaments(5)` arena_log window stays the stage-2 history it has
  always been.
"""
from __future__ import annotations

import collections
import gc
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from mind.config import SELECTION, SelectionConfig
from mind.evolution.action_utils import triage_family
from mind.evolution.arena_log import ArenaLog
from mind.evolution.orchestrator import TournamentOutcome, run_tournament
from mind.evolution.probe import run_probe
from mind.evolution.sampling import Candidate, sample_candidates_for_triage
from mind.evolution.snapshot import capture, restore
from mind.mutations.dispatcher import (
    apply as apply_mutation,
    enumerate_all_actions,
)


# Single source of truth: `SelectionConfig.hard_veto_reasons`. The module-level
# constant below mirrors the default for tests/other readers that don't want
# the config dependency; live tournament dispatch reads from cfg at call time
# so monkeypatched configs land correctly (Remediation §3.A2).
_HARD_VETO_REASONS: frozenset[str] = SELECTION.hard_veto_reasons


def _is_hard_veto(reason: str | None, cfg: SelectionConfig = SELECTION) -> bool:
    """True if the probe veto means this candidate cannot survive to stage-2.

    `invalid_action: <ExcType>` carries the exception type; match by the
    "invalid_action: " prefix exactly (with colon+space) so a hypothetical
    future veto reason that merely starts with "invalid_action" cannot
    accidentally be classified as hard.
    """
    if reason is None:
        return False
    if reason in cfg.hard_veto_reasons:
        return True
    return reason.startswith("invalid_action: ")


def _is_reroll_trigger(reason: str | None, triage_cfg) -> bool:
    """True if the veto means we should draw a replacement instead of letting
    the slot stay vetoed. OOM intentionally excluded — see TriageConfig docstring.
    """
    if reason is None:
        return False
    if reason in triage_cfg.reroll_veto_reasons:
        return True
    # `invalid_action: <ExcType>` matches by prefix when the bare token is in
    # the configured set (default reroll_veto_reasons includes "invalid_action").
    if "invalid_action" in triage_cfg.reroll_veto_reasons and reason.startswith(
        "invalid_action: "
    ):
        return True
    return False


def _draw_replacement_action(
    all_actions: list[str],
    tried: set[str | None],
    micro_blacklist: set[str],
    persistent_blacklist: set[str] | None,
    rng: np.random.Generator,
) -> str | None:
    """Pick one untried, un-blacklisted action from the full pool. None if pool exhausted.

    `tried` includes every action queued or already evaluated this tournament —
    callers must seed it with the initial 50 stage-1 candidates BEFORE the loop
    starts, otherwise a re-roll can accidentally pick a still-pending candidate
    and probe it twice.
    """
    persistent = persistent_blacklist or set()
    remaining = [
        a for a in all_actions
        if a not in tried and a not in micro_blacklist and a not in persistent
    ]
    if not remaining:
        return None
    return str(rng.choice(remaining))


def _tail_mean(eval_pts: list[float], window: int) -> float:
    """Mean of the last `window` eval points. NaN-safe sentinel for empty.

    Empty `loss_eval_pts` means the probe vetoed before any eval — caller
    should already have filtered those out, but we return +inf so they
    never survive a min-by-tail-mean selection.
    """
    if not eval_pts:
        return float("inf")
    return float(np.mean(eval_pts[-window:]))


def _action_family(action: str | None) -> str:
    """Classify an action into a mutation family for quota-based selection.

    Stage-1 intentionally uses coarser families than scoring/sampling so width
    or topology variants cannot monopolize survivor slots.
    """
    return triage_family(action)


def select_survivors(
    stage1_records: list[tuple[Candidate, dict[str, Any]]],
    top_k: int,
    eval_tail_window: int,
) -> list[Candidate]:
    """Pick top-K survivors with family-balanced round-robin quota.

    Algorithm:
      1. Filter hard-vetoed candidates.
      2. Group by `_action_family`; sort each group by tail-loss ascending.
      3. Pick up to two quality families by best tail score.
      4. Reserve one growth lane for width/depth when available.
      5. Fill remaining slots round-robin by family order.

    This guarantees up to `top_k` distinct families in the survivor set when
    possible; if fewer families have candidates, subsequent passes pick the
    next-best within the same families (mirroring old best-K behavior).

    Why round-robin instead of pure best-K: 660-candidate analysis showed pure
    best-K filled 4/4 survivor slots with width every late-phase tournament
    (95% survival) while depth/attn/position got 0% survival — even though
    those families showed comparable recovery slopes, just from higher
    init-disrupted baselines. The 30-step probe doesn't give them time to
    catch up in absolute loss. Stage-2's 600-step probe does — so we route
    diversity through at stage-1 and let stage-2 fairly evaluate.
    """
    # Filter hard vetoes + compute per-candidate tail score (lower = better).
    scored: list[tuple[float, int, Candidate]] = []
    for idx, (cand, probe) in enumerate(stage1_records):
        if _is_hard_veto(probe.get("veto_reason")):
            continue
        eval_pts = list(probe.get("loss_eval_pts") or [])
        score = _tail_mean(eval_pts, eval_tail_window)
        scored.append((score, idx, cand))

    if not scored:
        return []

    # Group by family, sort each family ascending by (score, idx) for stability.
    by_family: dict[str, list[tuple[float, int, Candidate]]] = {}
    for entry in scored:
        fam = _action_family(entry[2].action)
        by_family.setdefault(fam, []).append(entry)
    for entries in by_family.values():
        entries.sort(key=lambda t: (t[0], t[1]))

    # Family processing order: best-in-family score ascending (best family first).
    # Tie-break by family name for determinism.
    merit_order = sorted(by_family.keys(), key=lambda f: (by_family[f][0][0], f))

    survivors: list[Candidate] = []
    selected_actions: set[str | None] = set()
    selected_families: set[str] = set()

    def take_from_family(fam: str, *, prefer_new_family: bool = False) -> bool:
        if prefer_new_family and fam in selected_families:
            return False
        while by_family.get(fam):
            _, _, cand = by_family[fam].pop(0)
            if cand.action in selected_actions:
                continue
            survivors.append(cand)
            selected_actions.add(cand.action)
            selected_families.add(fam)
            return True
        return False

    # Two quality lanes: top-scoring distinct families.
    for fam in merit_order:
        if len(survivors) >= min(2, top_k):
            break
        take_from_family(fam, prefer_new_family=True)

    # One growth lane: prefer an unselected width/depth family if available,
    # otherwise take the best remaining growth candidate.
    if len(survivors) < top_k:
        growth_entries: list[tuple[int, float, int, str]] = []
        for fam in ("width", "depth"):
            if by_family.get(fam):
                score, idx, _ = by_family[fam][0]
                already_selected = 1 if fam in selected_families else 0
                growth_entries.append((already_selected, score, idx, fam))
        if growth_entries:
            _, _, _, fam = sorted(growth_entries, key=lambda t: (t[0], t[1], t[2]))[0]
            take_from_family(fam)

    # Fill remaining slots: first prefer new families, then allow second-best
    # candidates from already selected families if the slate is still short.
    while len(survivors) < top_k:
        added_this_pass = False
        for fam in merit_order:
            if take_from_family(fam, prefer_new_family=True):
                added_this_pass = True
                if len(survivors) >= top_k:
                    return survivors
        if added_this_pass:
            continue
        for fam in merit_order:
            if take_from_family(fam):
                added_this_pass = True
                if len(survivors) >= top_k:
                    return survivors
        if not added_this_pass:
            break  # all families exhausted
    return survivors


def _write_triage_log(
    path: Path,
    tournament_id: int,
    stage1_records: list[tuple[Candidate, dict[str, Any]]],
    survivor_actions: set[str | None],
) -> None:
    """Append one row per stage-1 candidate. JSONL, schema-free for now."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for cand, probe in stage1_records:
        rows.append({
            "tournament_id": tournament_id,
            "tournament_stage": "stage1",
            "action": cand.action,
            "family": triage_family(cand.action),
            "slot_role": cand.slot_role,
            "is_no_op": cand.action is None,
            "veto_reason": probe.get("veto_reason"),
            "bucket_losses": dict(probe.get("bucket_val_loss") or {}),
            "loss_eval_pts": list(probe.get("loss_eval_pts") or []),
            "grad_norm_history": list(probe.get("grad_norm_history") or []),
            "param_delta_M": float(probe.get("param_delta_M", 0.0)),
            "probe_wall_clock_sec": float(probe.get("probe_wall_clock_sec", 0.0)),
            "mutation_metadata": dict(probe.get("mutation_metadata") or {}),
            "survived_to_stage2": cand.action in survivor_actions,
        })
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_triaged_tournament(
    model,
    train_corpus,
    bucket_corpora: dict[str, Any],
    optim: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None = None,
    *,
    tournament_id: int = 0,
    pre_event_val_loss: float,
    pre_event_bucket_loss: dict[str, float] | None = None,
    no_op_grad_norm_p99: float | None = None,
    no_op_train_val_gap: float | None = None,
    arena_log_path: Path | str | None = None,
    triage_log_path: Path | str | None = None,
    rng_seed: int = 0,
    probe_kwargs: dict | None = None,
    cfg: SelectionConfig = SELECTION,
    recent_winners: list[str | None] | None = None,
    family_try_counts: dict[str, int] | None = None,
    progress_cb: Callable[[dict], None] | None = None,
    blacklist: set[str] | None = None,
    signal_snapshot=None,
) -> TournamentOutcome:
    """Two-stage tournament: cheap survey → full V0 tournament on top-K survivors.

    Returns the same `TournamentOutcome` shape as `run_tournament` so callers
    (engine, tests) can treat the two paths interchangeably. Wall-clock on
    `outcome.wall_clock_sec` covers stage-1 + stage-2 (set by stage-2 since it
    builds the outcome); we additionally fold stage-1 elapsed into the value.
    """
    triage_cfg = cfg.triage
    rng = np.random.default_rng(rng_seed)
    t0 = time.time()

    # 1. Capture snapshot once (stage-1 + stage-2 both restore from it).
    snapshot = capture(
        model, optim, scaler,
        pre_event_val_loss=pre_event_val_loss,
        pre_event_bucket_loss=pre_event_bucket_loss,
        tournament_index=tournament_id,
    )

    # 2. Stage-1 sampling — uniform breadth + near-miss family bias (Faz 14.F).
    # Read the last `near_miss_lookback` tournaments from arena_log so a recent
    # near-miss's family gets reserved budget in stage-1.
    recent_rows: list[dict] = []
    if arena_log_path is not None:
        log_path = Path(arena_log_path)
        if log_path.exists():
            recent_rows = ArenaLog(log_path).last_n_tournaments(triage_cfg.near_miss_lookback)

    actions = enumerate_all_actions(
        model,
        watchdog_blacklist=blacklist,
        signal_snapshot=signal_snapshot,
    )
    stage1_candidates = sample_candidates_for_triage(
        actions,
        n=triage_cfg.stage1_candidates,
        rng=rng,
        blacklist=blacklist,
        recent_rows=recent_rows,
        family_bias_n=triage_cfg.near_miss_family_bias_n,
        signal_snapshot=signal_snapshot,
        topology_signal_bias_n=triage_cfg.topology_signal_bias_n,
    )

    if progress_cb is not None:
        progress_cb({
            "event": "triage_stage1_start",
            "tournament_id": tournament_id,
            "n_candidates": len(stage1_candidates),
        })

    # 3. Stage-1 cheap probes — with instant re-roll on NaN/Inf/grad_explode/invalid_action.
    stage1_probe_kwargs = dict(probe_kwargs or {})
    stage1_probe_kwargs["probe_steps"] = triage_cfg.stage1_probe_steps
    stage1_probe_kwargs.setdefault("cfg", cfg)

    # `tried` seeds with ALL initial candidates so a re-roll never picks an
    # action that is still pending in `queue` (advisor-flagged bug: without
    # this, mid-loop reroll could draw queue[15]'s action and probe it twice).
    tried: set[str | None] = {c.action for c in stage1_candidates}
    micro_blacklist: set[str] = set()
    reroll_budget = triage_cfg.reroll_budget
    cuda_available = torch.cuda.is_available()

    queue: collections.deque[Candidate] = collections.deque(stage1_candidates)
    stage1_records: list[tuple[Candidate, dict[str, Any]]] = []
    probe_idx = 0

    while queue:
        cand = queue.popleft()
        restore(model, optim, snapshot, scaler)

        # Apply mutation (may raise) → run probe (returns veto_reason on NaN/etc).
        try:
            masked = apply_mutation(model, cand.action, signal_snapshot=signal_snapshot)
            probe = run_probe(
                model, train_corpus, bucket_corpora,
                masked_block=masked,
                no_op_grad_norm_p99=no_op_grad_norm_p99,
                **stage1_probe_kwargs,
            )
            probe["action"] = cand.action
            probe["mutation_metadata"] = getattr(masked, "mutation_metadata", {})
        except (KeyError, ValueError, TypeError, NotImplementedError) as exc:
            probe = {
                "veto_reason": f"invalid_action: {type(exc).__name__}",
                "bucket_val_loss": {},
                "loss_eval_pts": [],
                "grad_norm_history": [],
                "param_delta_M": 0.0,
                "probe_wall_clock_sec": 0.0,
                "action": cand.action,
            }

        veto = probe.get("veto_reason")

        if (
            _is_reroll_trigger(veto, triage_cfg)
            and reroll_budget > 0
            and cand.action is not None
        ):
            # Patlamış geni mikro-blacklist'e al ki yeni çekim aynısını
            # tesadüfen tekrar çekemesin (turnuva-içi, persistent değil).
            micro_blacklist.add(cand.action)
            if triage_cfg.empty_cache_after_reroll_veto and cuda_available:
                torch.cuda.empty_cache()
            replacement_action = _draw_replacement_action(
                actions, tried, micro_blacklist, blacklist, rng,
            )
            if replacement_action is not None:
                reroll_budget -= 1
                tried.add(replacement_action)
                queue.append(Candidate(
                    slot_role="triage_reroll",
                    action=replacement_action,
                ))
                # Failed probe yine kaydedilir (slot_role değişerek) — `_is_hard_veto`
                # zaten süzecek, ama `triage_log.jsonl`'de "hangi family ne kadar
                # patlıyor" post-hoc analizi için kalıcı kalsın.
                failed_cand = Candidate(
                    slot_role="triage_reroll_failed",
                    action=cand.action,
                )
                stage1_records.append((failed_cand, probe))
                if progress_cb is not None:
                    progress_cb({
                        "event": "triage_reroll",
                        "tournament_id": tournament_id,
                        "candidate_idx": probe_idx,
                        "failed_action": cand.action,
                        "veto_reason": veto,
                        "replacement_action": replacement_action,
                        "budget_remaining": reroll_budget,
                    })
                probe_idx += 1
                continue
            elif progress_cb is not None:
                progress_cb({
                    "event": "triage_reroll_pool_exhausted",
                    "tournament_id": tournament_id,
                    "failed_action": cand.action,
                    "veto_reason": veto,
                })
            # düşmeye devam → aşağıdaki normal kayıt yolu (slot vetolu kalır)

        stage1_records.append((cand, probe))
        try:
            del masked
        except UnboundLocalError:
            pass
        gc.collect()
        if cfg.empty_cache_after_each_probe and cuda_available:
            torch.cuda.empty_cache()

        if progress_cb is not None:
            progress_cb({
                "event": "triage_probe_end",
                "stage": 1,
                "candidate_idx": probe_idx,
                "action": cand.action,
                "veto_reason": veto,
            })
        probe_idx += 1

    # 4. Survivor selection.
    survivors = select_survivors(
        stage1_records,
        top_k=triage_cfg.top_k_survivors,
        eval_tail_window=cfg.eval_tail_window,
    )
    survivor_actions: set[str | None] = {c.action for c in survivors}

    # 5. Write triage log (stage-1 telemetry).
    if triage_log_path is not None:
        _write_triage_log(Path(triage_log_path), tournament_id, stage1_records, survivor_actions)

    if progress_cb is not None:
        progress_cb({
            "event": "triage_stage1_end",
            "tournament_id": tournament_id,
            "survivors": [c.action for c in survivors],
            "n_hard_vetoed": sum(1 for _c, p in stage1_records if _is_hard_veto(p.get("veto_reason"))),
        })

    # 6. Build stage-2 candidate slate: [no_op] + survivors.
    stage2_candidates: list[Candidate] = [Candidate(slot_role="no_op", action=None)]
    for cand in survivors:
        stage2_candidates.append(Candidate(slot_role="survivor", action=cand.action))

    # 7. Restore to pre-tournament state before stage-2 (clean entry).
    restore(model, optim, snapshot, scaler)

    # 8. Hand off to single-stage tournament with the survivors.
    outcome = run_tournament(
        model, train_corpus, bucket_corpora, optim, scaler,
        tournament_id=tournament_id,
        pre_event_val_loss=pre_event_val_loss,
        pre_event_bucket_loss=pre_event_bucket_loss,
        no_op_grad_norm_p99=no_op_grad_norm_p99,
        no_op_train_val_gap=no_op_train_val_gap,
        arena_log_path=arena_log_path,
        rng_seed=rng_seed,
        probe_kwargs=probe_kwargs,
        cfg=cfg,
        recent_winners=recent_winners,
        family_try_counts=family_try_counts,
        progress_cb=progress_cb,
        blacklist=blacklist,
        pre_captured_snapshot=snapshot,
        candidates_override=stage2_candidates,
        signal_snapshot=signal_snapshot,
    )

    # Fold stage-1 wall-clock into the outcome so engine telemetry doesn't
    # under-report the true tournament cost.
    outcome.wall_clock_sec = time.time() - t0
    return outcome
