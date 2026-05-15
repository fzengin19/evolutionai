"""Tournament orchestrator — wires snapshot + sampler + probe + scoring.

This is the single entry point that runs a complete tournament:
  1. Capture snapshot of model/optim/scaler/RNG.
  2. Sample K=5 candidates via `sample_candidates`.
  3. For each candidate (no_op first):
       a. Restore snapshot.
       b. Apply atom_swap (if non-no_op) — wraps the block in MaskedBlock.
       c. Run probe (Faz 5 probe.py).
       d. Append record to arena_log.
  4. Evaluate composite, Pareto, CI gates with `evaluate_tournament`.
  5. If COMMIT: leave the winner's MaskedBlock in place at mask=1.
     If STEADY: final restore so the model is unchanged.

The orchestrator is called BY the engine state machine in Faz 6 — not by a
human button. See `feedback_no_manual_tournament_trigger.md`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from mind.config import SELECTION, SelectionConfig
from mind.evolution.arena_log import ArenaLog, ArenaRecord
from mind.evolution.probe import run_probe
from mind.evolution.sampling import Candidate, sample_candidates
from mind.evolution.snapshot import TournamentSnapshot, capture, restore
from mind.evolution.tournament import (
    METRIC_NAMES,
    TournamentVerdict,
    evaluate_tournament,
    material_stats_for,
    raw_metrics,
)
from mind.model.masked_block import MaskedBlock
from mind.model.masked_cross import MaskedCross
from mind.mutations.dispatcher import (
    absorb as absorb_mutation,
    apply as apply_mutation,
    enumerate_all_actions,
)


@dataclass
class TournamentOutcome:
    verdict: TournamentVerdict
    candidates: list[Candidate]
    records: list[dict]                # raw per-candidate dicts (probe output + metrics)
    tournament_id: int
    wall_clock_sec: float
    new_optim: Any = None              # set when COMMIT — caller must rebind
    # Faz 12: pre-commit snapshot stashed for watchdog rollback. Only populated
    # on the COMMIT path; None on STEADY verdicts. Engine keeps a reference
    # alive for the watchdog window so a real model rollback is possible.
    pre_commit_snapshot: TournamentSnapshot | None = None


def _record_to_arena(
    *,
    tournament_id: int,
    cand_idx: int,
    cand: Candidate,
    probe: dict,
    post_probe_veto_reason: str | None,
    composite: float | None,
    per_metric_z: dict[str, float] | None,
    pareto_wins: int,
    diversity_penalty: float,
    diversity_bonus: float,
    bootstrap_ci: tuple[float, float] | None,
    ci_overlaps: bool,
    is_winner: bool,
) -> ArenaRecord:
    return ArenaRecord(
        tournament_id=tournament_id,
        candidate_idx=cand_idx,
        action=cand.action,
        slot_role=cand.slot_role,
        veto_reason=probe.get("veto_reason"),
        post_probe_veto_reason=post_probe_veto_reason,
        bucket_val_loss=dict(probe.get("bucket_val_loss") or {}),
        loss_eval_pts=list(probe.get("loss_eval_pts") or []),
        grad_norm_history=list(probe.get("grad_norm_history") or []),
        param_delta_M=float(probe.get("param_delta_M", 0.0)),
        probe_param_delta_M=float(probe.get("probe_param_delta_M", probe.get("param_delta_M", 0.0))),
        net_param_delta_M=float(probe.get("net_param_delta_M", probe.get("param_delta_M", 0.0))),
        probe_wall_clock_sec=float(probe.get("probe_wall_clock_sec", 0.0)),
        composite_score=None if composite is None else float(composite),
        metric_z_scores=dict(per_metric_z or {}),
        material_mean_gain=probe.get("material_mean_gain"),
        material_risk_adjusted_gain=probe.get("material_risk_adjusted_gain"),
        material_worst_bucket_delta=probe.get("material_worst_bucket_delta"),
        material_gate_pass=bool(probe.get("material_gate_pass", False)),
        material_gate_reason=probe.get("material_gate_reason"),
        promotion_eligible=bool(probe.get("promotion_eligible", False)),
        promotion_attempted=bool(probe.get("promotion_attempted", False)),
        promotion_passed=bool(probe.get("promotion_passed", False)),
        promotion_bucket_val_loss=dict(probe.get("promotion_bucket_val_loss") or {}),
        promotion_no_op_bucket_val_loss=dict(probe.get("promotion_no_op_bucket_val_loss") or {}),
        promotion_mean_gain=probe.get("promotion_mean_gain"),
        promotion_risk_adjusted_gain=probe.get("promotion_risk_adjusted_gain"),
        promotion_worst_bucket_delta=probe.get("promotion_worst_bucket_delta"),
        pareto_wins_vs_no_op=int(pareto_wins),
        diversity_penalty=float(diversity_penalty),
        diversity_bonus=float(diversity_bonus),
        bootstrap_ci=bootstrap_ci,
        ci_overlaps_no_op=bool(ci_overlaps),
        is_winner=bool(is_winner),
    )


def _promotion_candidate_idx(
    candidates: list[Candidate],
    records: list[dict],
    verdict: TournamentVerdict,
) -> int | None:
    ranked: list[tuple[float, float, float, float, int]] = []
    for i in range(1, min(len(candidates), len(records), len(verdict.material))):
        m = verdict.material[i]
        if not m.promotion_eligible:
            continue
        ranked.append((
            m.mean_gain,
            m.risk_adjusted_gain,
            -m.worst_bucket_delta,
            float(verdict.composite[i]) if i < len(verdict.composite) else 0.0,
            i,
        ))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    return ranked[0][-1]


def _run_growth_promotion(
    *,
    model,
    train_corpus,
    bucket_corpora: dict[str, Any],
    optim: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    snapshot: TournamentSnapshot,
    candidates: list[Candidate],
    records: list[dict],
    verdict: TournamentVerdict,
    probe_kwargs: dict,
    cfg: SelectionConfig,
    rng_seed: int,
    progress_cb: Callable[[dict], None] | None,
) -> None:
    if not cfg.promotion_enabled or verdict.winner_idx is not None:
        return
    idx = _promotion_candidate_idx(candidates, records, verdict)
    if idx is None:
        return
    action = candidates[idx].action
    if action is None:
        return

    if progress_cb is not None:
        progress_cb({"event": "promotion_start", "candidate_idx": idx, "action": action})

    promotion_kwargs = dict(probe_kwargs)
    promotion_kwargs["probe_steps"] = cfg.promotion_probe_steps
    promotion_kwargs["cfg"] = cfg
    promotion_kwargs["seed"] = int(rng_seed) + 424242

    restore(model, optim, snapshot, scaler)
    no_op_probe = run_probe(
        model,
        train_corpus,
        bucket_corpora,
        masked_block=None,
        **promotion_kwargs,
    )

    restore(model, optim, snapshot, scaler)
    try:
        masked_block = apply_mutation(model, action)
    except (KeyError, ValueError, TypeError, NotImplementedError) as exc:
        records[idx]["promotion_attempted"] = True
        records[idx]["promotion_passed"] = False
        records[idx]["promotion_gate_reason"] = f"promotion_invalid_action:{type(exc).__name__}"
        return
    cand_probe = run_probe(
        model,
        train_corpus,
        bucket_corpora,
        masked_block=masked_block,
        **promotion_kwargs,
    )
    cand_probe["action"] = action

    stats = material_stats_for(
        cand_probe,
        no_op_probe.get("bucket_val_loss") or {},
        cfg=cfg,
        promotion_final=True,
    )
    records[idx]["promotion_attempted"] = True
    records[idx]["promotion_passed"] = bool(stats.gate_pass)
    records[idx]["promotion_bucket_val_loss"] = dict(cand_probe.get("bucket_val_loss") or {})
    records[idx]["promotion_no_op_bucket_val_loss"] = dict(no_op_probe.get("bucket_val_loss") or {})
    records[idx]["promotion_mean_gain"] = float(stats.mean_gain)
    records[idx]["promotion_risk_adjusted_gain"] = float(stats.risk_adjusted_gain)
    records[idx]["promotion_worst_bucket_delta"] = float(stats.worst_bucket_delta)
    records[idx]["promotion_gate_reason"] = stats.gate_reason

    if stats.gate_pass:
        records[idx]["material_mean_gain"] = float(stats.mean_gain)
        records[idx]["material_risk_adjusted_gain"] = float(stats.risk_adjusted_gain)
        records[idx]["material_worst_bucket_delta"] = float(stats.worst_bucket_delta)
        records[idx]["material_gate_pass"] = True
        records[idx]["material_gate_reason"] = stats.gate_reason
        verdict.material[idx] = stats
        verdict.winner_idx = idx
        verdict.winner_action = action
        verdict.reason = "COMMIT: growth-promotion"

    if progress_cb is not None:
        progress_cb({
            "event": "promotion_end",
            "candidate_idx": idx,
            "action": action,
            "passed": bool(stats.gate_pass),
            "mean_gain": float(stats.mean_gain),
        })


def run_tournament(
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
    rng_seed: int = 0,
    probe_kwargs: dict | None = None,
    cfg: SelectionConfig = SELECTION,
    recent_winners: list[str | None] | None = None,
    family_try_counts: dict[str, int] | None = None,
    progress_cb: Callable[[dict], None] | None = None,
    blacklist: set[str] | None = None,
    pre_captured_snapshot: TournamentSnapshot | None = None,
    candidates_override: list[Candidate] | None = None,
) -> TournamentOutcome:
    """Run one full tournament and return the outcome.

    `bucket_corpora` is a dict of {bucket_name: MemmapCorpus}; the probe
    averages val loss across them. V0 ships with 2 buckets.

    `probe_kwargs` overrides the probe defaults (probe_steps, batch_size, ...).
    The caller can tune for smoke vs. full at the call site without touching
    config.
    """
    probe_kwargs = dict(probe_kwargs or {})
    probe_kwargs.setdefault("probe_steps", cfg.probe_steps)
    probe_kwargs.setdefault("cfg", cfg)

    t0 = time.time()

    rng = np.random.default_rng(rng_seed)

    # Faz 14: triage layer pre-samples + pre-captures and feeds them in. When
    # not in triage mode, run the normal sampler against full action enumeration.
    if candidates_override is not None:
        candidates = list(candidates_override)
    else:
        actions = enumerate_all_actions(model)
        recent_rows: list[dict] = []
        if arena_log_path is not None:
            recent_rows = ArenaLog(arena_log_path).last_n_tournaments(5)
        candidates = sample_candidates(actions, recent_rows, rng=rng, cfg=cfg, blacklist=blacklist)

    if pre_captured_snapshot is not None:
        snapshot = pre_captured_snapshot
    else:
        snapshot = capture(
            model, optim, scaler,
            pre_event_val_loss=pre_event_val_loss,
            pre_event_bucket_loss=pre_event_bucket_loss,
            tournament_index=tournament_id,
        )

    if progress_cb is not None:
        progress_cb({
            "event": "tournament_start",
            "tournament_id": tournament_id,
            "candidates": [{"slot_role": c.slot_role, "action": c.action} for c in candidates],
        })

    records: list[dict] = []
    masked_blocks: list[MaskedBlock | MaskedCross | None] = []

    for i, cand in enumerate(candidates):
        if progress_cb is not None:
            progress_cb({"event": "probe_start", "candidate_idx": i, "action": cand.action})

        # Roll back to pristine state before applying THIS candidate's mutation.
        restore(model, optim, snapshot, scaler)

        masked_block: MaskedBlock | MaskedCross | None = None
        if cand.action is not None:
            try:
                masked_block = apply_mutation(model, cand.action)
            except (KeyError, ValueError, TypeError, NotImplementedError) as exc:
                # Sampler gave us something the model doesn't support yet
                # (e.g. `latent` position is reserved). Log as a veto so the
                # slot is recorded; no probe runs; sampler can retry next time.
                records.append({
                    "veto_reason": f"invalid_action: {type(exc).__name__}",
                    "bucket_val_loss": {},
                    "loss_eval_pts": [],
                    "grad_norm_history": [],
                    "param_delta_M": 0.0,
                    "probe_param_delta_M": 0.0,
                    "net_param_delta_M": 0.0,
                    "probe_wall_clock_sec": 0.0,
                    "action": cand.action,
                })
                masked_blocks.append(None)
                continue

        probe = run_probe(
            model, train_corpus, bucket_corpora,
            no_op_grad_norm_p99=no_op_grad_norm_p99 if cand.action is not None else None,
            masked_block=masked_block,
            **probe_kwargs,
        )
        probe["action"] = cand.action
        records.append(probe)
        masked_blocks.append(masked_block)

        if progress_cb is not None:
            progress_cb({
                "event": "probe_end",
                "candidate_idx": i,
                "veto_reason": probe.get("veto_reason"),
                "probe_wall_clock_sec": probe.get("probe_wall_clock_sec"),
            })

    # No-op grad p99 — feed it back for subsequent calls.
    no_op_grads = records[0].get("grad_norm_history") or []
    if no_op_grads:
        # We didn't have the no_op p99 at probe-start, but it's needed for
        # post-hoc analysis; stash it on the no_op record.
        records[0]["grad_norm_p99"] = float(np.percentile(no_op_grads, 99))

    # Verdict
    verdict = evaluate_tournament(
        candidates=records,
        pre_event_val_loss=pre_event_val_loss,
        no_op_grad_norm_p99=records[0].get("grad_norm_p99"),
        no_op_train_val_gap=no_op_train_val_gap,
        recent_winners=recent_winners,
        family_try_counts=family_try_counts,
        tournament_index=tournament_id,
        cfg=cfg,
    )
    _run_growth_promotion(
        model=model,
        train_corpus=train_corpus,
        bucket_corpora=bucket_corpora,
        optim=optim,
        scaler=scaler,
        snapshot=snapshot,
        candidates=candidates,
        records=records,
        verdict=verdict,
        probe_kwargs=probe_kwargs,
        cfg=cfg,
        rng_seed=rng_seed,
        progress_cb=progress_cb,
    )

    # Persist arena_log + decide final model state. We split veto provenance:
    # probe-time vetoes already live on `probe["veto_reason"]`; verdict-level
    # vetoes (bucket_worst, train_val_gap) only fire when probe-time was clean,
    # so they land in `post_probe_veto_reason` so each kind stays independently
    # visible in offline analysis.
    if arena_log_path is not None:
        log = ArenaLog(arena_log_path)
        for i, (cand, probe) in enumerate(zip(candidates, records)):
            probe_v = probe.get("veto_reason")
            verdict_v = verdict.veto_reasons[i] if i < len(verdict.veto_reasons) else None
            post_v = verdict_v if probe_v is None else None
            log.append(_record_to_arena(
                tournament_id=tournament_id,
                cand_idx=i,
                cand=cand,
                probe=probe,
                post_probe_veto_reason=post_v,
                composite=verdict.composite[i] if i < len(verdict.composite) else None,
                per_metric_z=verdict.per_metric_z[i] if i < len(verdict.per_metric_z) else {},
                pareto_wins=verdict.pareto_wins[i] if i < len(verdict.pareto_wins) else 0,
                diversity_penalty=verdict.diversity[i].penalty if i < len(verdict.diversity) else 0.0,
                diversity_bonus=verdict.diversity[i].bonus if i < len(verdict.diversity) else 0.0,
                bootstrap_ci=verdict.bootstrap_ci[i] if i < len(verdict.bootstrap_ci) else None,
                ci_overlaps=verdict.ci_overlaps_no_op[i] if i < len(verdict.ci_overlaps_no_op) else False,
                is_winner=(verdict.winner_idx == i),
            ))

    # Final model state: STEADY → restore snapshot; COMMIT → leave winner masked at 1.
    new_optim = None
    pre_commit_snapshot: TournamentSnapshot | None = None
    if verdict.winner_idx is None:
        restore(model, optim, snapshot, scaler)
    else:
        # Restore everything (so probe weight noise doesn't leak in), then
        # re-apply only the winning mutation as a fresh MaskedBlock, then
        # "absorb" by replacing model.blocks[i] with the new Block.
        restore(model, optim, snapshot, scaler)
        winner_mb = apply_mutation(model, verdict.winner_action)
        winner_mb.set_mask(1.0)   # ramp already happened during the probe
        # Absorb per dispatcher contract (atom/micro/depth_add/dup → replace,
        # depth_remove → delete). MaskedBlock is located by identity inside
        # `absorb_mutation`, robust to any index shifts.
        absorb_mutation(
            model,
            winner_mb,
            verdict.winner_action,
            topology_prune_gate_threshold=cfg.topology_prune_gate_threshold,
        )
        # The old layer's params are gone from the model, so the snapshot's
        # optim state references dead tensors. Rebuild from scratch — momentum
        # for the swapped layer is invalid anyway (different connectivity).
        # Other layers' momentum is lost too; acceptable cost for V0 (a few
        # hundred steady steps re-accumulate it).
        from mind.training.optimizer import build_optimizer
        new_optim = build_optimizer(model)
        # Faz 12: hand the pre-commit snapshot back to the engine so the
        # watchdog can perform a real model rollback if val_loss regresses.
        # The snapshot was captured before any probe mutation ran, so it
        # represents the exact pre-COMMIT state the engine can revert to.
        pre_commit_snapshot = snapshot

    if progress_cb is not None:
        progress_cb({
            "event": "tournament_end",
            "reason": verdict.reason,
            "winner_action": verdict.winner_action,
        })

    return TournamentOutcome(
        verdict=verdict,
        candidates=candidates,
        records=records,
        tournament_id=tournament_id,
        wall_clock_sec=time.time() - t0,
        new_optim=new_optim,
        pre_commit_snapshot=pre_commit_snapshot,
    )
