"""Autonomous progressive-fidelity data loop (campaign plan section 9).

Drives generator candidates through a fidelity ladder, collecting the labelled
dataset the predictor will eventually train on. It DRIVES the existing probe /
dock / feature machinery -- it owns no step loop.

Tiers (successive-halving, NOT a bracket tournament -- probes are independent):
  * Tier-0 (N=50): deterministic safety screen and first feature frontier. HARD failures
    (construct_fail / identity / sustained diverge / NaN / dead gradient) are
    losers; SOFT-only failures (gate shock, transient loss spike) are
    QUARANTINED -- logged and excluded from ranked selection. The historical
    rescue lane is optional and disabled for the final factory campaign.
    Clean survivors go to Tier-1.
  * Tier-1..3 (N=125/400/1000): full exact-attached_loss + trajectory +
    cost-normalized features. Promotion to the deeper tier is by a COST-NORMALIZED
    composite (never raw loss) with a diversity cap, recomputed PURELY from the
    logged rows (resume cannot drift it). Rescue members continue past N=50 only
    if they meet the pre-registered joint recovery criterion (metrics.
    recovery_criterion); consecutive generations are isolated by generation_id.

Power-loss-safe: each completed candidate is appended to the durable jsonl
IMMEDIATELY (fsync'd) with promoted_to_next_tier=None, so a crash loses at most the
one in-flight candidate -- never a whole tier's worth of buffered rows. The dataset
is append-only keyed by (candidate_id, tier, N); a restart skips finished cells,
tolerates a torn trailing line, and recomputes promotions purely from the rows.
Promotion decisions (a whole-tier verdict) live in the atomically-written manifest
(promotions_per_tier), NOT in the null row field. Generation is deterministic (same
seed -> same candidates), so a resumed run rebuilds the exact same candidate set.

Status: the GPU overnight is USER-triggered. This module is the driver; nothing
here starts training or touches the live process.
"""

from __future__ import annotations

import argparse
import dataclasses as dc
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import anchor_suite as AS
import campaign_schema as CS
import candidate_mix as CM
import log as L
import metrics as M
import promotion_policy as PP
import random_legos as RL
import reference_assets as RA
import scale_profile as SPR
from base_loader import resolve_base_ckpt
from legos import Candidate
from phase1_gonogo import (
    RESULTS,
    _evaluate,
    _mamba2_fused_preflight,
    _provenance,
    _sha256,
)
from probe import CPU_PROBE_BATCH, resolve_perf_fast
from scale_profile import ArchTarget
from train_scaled_base import scaled_spec

# The successive-halving promotion policy id stamped on every rich row (task 7):
# the historical constant ``coverage_bootstrap`` label is retired.
SELECTION_POLICY_ID = "successive_halving_with_audit_1"
DEV_BIN_NAME = "dev.bin"
CALIBRATION_SCHEMA_VERSION = "scale_threshold_calibration_v2"

# (tier, N). LADDER-2 (docs/plans/2026-07-13-ladder2-data-protocol.md):
# tier-0 (N50) probes EVERY candidate (safety screen + ranking input -- the
# retired N20 screen ranked nothing and its dock signals are re-measured at
# every horizon anyway); N125 is the truncated main deep-label tier (rank
# saturation, replay-validated); N400 the long-horizon tier; N1000 the
# stratified extreme-horizon anchor tier (checkpoint saved).
TIERS: tuple[tuple[int, int], ...] = ((0, 50), (1, 125), (2, 400), (3, 1000))
# Per-tier TOTAL promotion budgets at the reference pool of 500 (strata inside:
# CS.strata_counts). Tier0 -> None = every candidate.
PROMOTE_K: dict[int, int | None] = CS.promotion_counts(500)
DIVERSITY_MAX_PER_SIGNATURE = 6  # cap identical attention signatures in a tier


# --------------------------------------------------------------------------
# Pure promotion logic (recomputed from logged rows -- resume-safe, no state).
# --------------------------------------------------------------------------


def _signature(row: dict) -> tuple:
    md = row.get("generator_metadata", {})
    return (
        tuple(md.get("attention_sequence", ())),
        tuple(md.get("ffn_kind_sequence", ())),
        tuple(md.get("norm_sequence", ())),
    )


def _zscores(values: list[float]) -> list[float]:
    vals = [float(v) for v in values]
    if not vals:
        return []
    mu = mean(vals)
    sd = pstdev(vals) or 1.0
    return [(v - mu) / sd for v in vals]


def composite_scores(rows: list[dict]) -> dict[str, float]:
    """Cost-normalized composite per candidate_id (raw loss is NEVER the signal):
    z(per-mparam improvement) + z(improvement acceleration) + alive - z(spike)."""

    def _f(r, k):
        v = (r.get("features") or {}).get(k)
        return float(v) if v is not None else 0.0

    imp = _zscores([_f(r, "loss_improvement_per_mparam") for r in rows])
    acc = _zscores([_f(r, "improvement_acceleration") for r in rows])
    spk = _zscores([_f(r, "max_loss_spike_pct") for r in rows])
    out: dict[str, float] = {}
    for i, r in enumerate(rows):
        alive = _f(r, "island_grad_alive_ratio")
        out[r["candidate_id"]] = imp[i] + 0.5 * acc[i] + 0.3 * alive - 0.5 * spk[i]
    return out


def select_promotions(
    rows: list[dict], k: int | None, *, max_per_signature: int = DIVERSITY_MAX_PER_SIGNATURE
) -> list[str]:
    """Top-``k`` safety-passed candidates by composite score, with a per-signature
    diversity cap so one attention/ffn/norm family cannot dominate. k=None -> every
    safety-passed candidate. PURE: identical output for identical rows."""
    survivors = [r for r in rows if not r.get("objective_broken", False)]
    if k is None:
        return [r["candidate_id"] for r in survivors]
    scores = composite_scores(survivors)
    ordered = sorted(survivors, key=lambda r: scores[r["candidate_id"]], reverse=True)
    picked: list[str] = []
    per_sig: dict[tuple, int] = defaultdict(int)
    for r in ordered:
        if len(picked) >= k:
            break
        sig = _signature(r)
        if per_sig[sig] >= max_per_signature:
            continue
        per_sig[sig] += 1
        picked.append(r["candidate_id"])
    return picked


def _rescue_pool_for(tier: int, rows_by_tier) -> list[str]:
    """The rescue-eligible candidate ids for entering ``tier`` (PURE, resume-safe).

    Entering tier 1: every QUARANTINED tier-0 candidate (soft-broken only: gate
    shock / transient spike, no hard flag) -- the seeded uniform draw then caps
    it at PP.RESCUE_QUOTA. Entering deeper tiers: ONLY rescue members that met
    the pre-registered joint recovery criterion at the previous horizon
    (council: N200/N400 strictly after qualification, never a fresh draw)."""
    prev_rows = rows_by_tier.get(int(tier) - 1, [])
    if int(tier) == 1:
        return sorted({str(r["candidate_id"]) for r in prev_rows if r.get("quarantined") is True})
    pool = {
        str(r["candidate_id"])
        for r in prev_rows
        if (
            (r.get("selection_context") or {}).get("selection_reason") == "quarantine_rescue"
            and (r.get("recovery") or {}).get("recovered") is True
        )
    }
    return sorted(pool)


def promotion_plan_for(
    tier,
    *,
    order,
    rows_by_tier,
    ladder,
    promote_k,
    seed,
    strata_by_tier=None,
    birth_ids=(),
    rescue_enabled=False,
):
    """The typed promotion plan for entering ``tier`` (strata + birth + optional rescue).
    Pure and resume-safe: recomputed from the logged prev-tier rows, so a restart
    yields identical audit/bottom/birth AND rescue membership. Tier 0 is the
    initial generation (every candidate, reason=initial_generation).

    LADDER-2: ``strata_by_tier`` maps tier -> {"top","random","bottom"}; the
    birth-random stream (``birth_ids``, drawn at generation birth) is followed
    through every tier up to N400 (tiers 1..2), never to N1000."""
    ladder_n = {int(t): int(n) for t, n in ladder}
    N = ladder_n[int(tier)]
    if int(tier) == 0:
        ids = [str(c) for c in order]
        decisions = {
            cid: PP.PromotionDecision(
                cid, N, "initial_generation", False, None, "unavailable", None, len(ids), 0
            )
            for cid in ids
        }
        return PP.PromotionPlan(
            N, None, tuple(ids), (), tuple(ids), len(ids), 0, int(seed), decisions
        )
    prev = int(tier) - 1
    rescue_pool = _rescue_pool_for(tier, rows_by_tier) if rescue_enabled else []
    rescue_k = (PP.RESCUE_QUOTA if int(tier) == 1 else len(rescue_pool)) if rescue_enabled else 0
    strata = (strata_by_tier or {}).get(int(tier))
    birth = list(birth_ids) if int(tier) in (1, 2) else []
    return PP.build_promotion_plan(
        rows_by_tier.get(prev, []),
        promote_k.get(prev),
        horizon=N,
        decision_input_horizon=ladder_n.get(prev),
        seed=int(seed),
        composite_fn=composite_scores,
        signature_fn=_signature,
        unranked_reason="safety_pass",
        rescue_pool_ids=rescue_pool,
        rescue_k=rescue_k,
        strata=strata,
        birth_ids=birth,
    )


# --------------------------------------------------------------------------
# Fixed-anchor retention suite wiring (GPU campaign path). The anchor MECHANISM
# (plan, fingerprint, atomic cache, delta math) is CPU-proven in anchor_suite +
# accept_phase_b_observations; here it is wired to the real dev corpus + grown
# net. Guarded to the cuda path: the CPU accept tests mock the probe and do not
# load the base, so anchor measurement stays off there (anchor_observation is a
# typed not_scheduled block until the GPU campaign runs).
# --------------------------------------------------------------------------


@dc.dataclass
class _AnchorCtx:
    plan: AS.AnchorPlan
    base_losses: list
    dev_corpus: object
    loss_fn: object
    device: str
    perf_fast: bool


def _score_net_over_anchors(net, ctx: _AnchorCtx, *, tolerant: bool = False):
    """Per-anchor scalar loss of ``net`` over the fixed anchor batches (real gate,
    no_grad). Mirrors the probe's CRN scoring path so base and candidate anchor
    losses are byte-comparable. ``tolerant`` (candidate scoring) returns None on a
    non-finite/erroring score instead of raising; the strict path (base scoring)
    raises, because the frozen base must never be non-finite."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    def _batch(row):
        x_np, y_np = ctx.dev_corpus.batch_from_starts(np.asarray(row, dtype=np.int64))
        return (
            torch.as_tensor(np.asarray(x_np), device=ctx.device, dtype=torch.long),
            torch.as_tensor(np.asarray(y_np), device=ctx.device, dtype=torch.long),
        )

    def _score(x, y) -> float:
        with torch.no_grad():
            if ctx.perf_fast:
                hidden = net(x, return_hidden=True)
                weight = getattr(getattr(net, "lm_head", None), "weight", None)
                out = ctx.loss_fn(
                    hidden.reshape(-1, hidden.size(-1)), y.reshape(-1), lm_head_weight=weight
                )
                return float(out.scalar)
            logits = net(x).float()
            return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)))

    # Candidate scoring is TOLERANT: a diverged grown net yields a non-finite anchor
    # loss -> None (logged as broken.diverge + a not-measured anchor block), NEVER
    # an uncaught raise that would abort the campaign on exactly that candidate. Base
    # scoring is STRICT: the frozen base must never be non-finite.
    if tolerant:
        return AS.candidate_anchor_losses(ctx.plan, _batch, _score)
    return AS.evaluate_anchor_losses(ctx.plan, _batch, _score)


def _setup_anchor_ctx(ckpt, spec, sha, scale_profile, *, device, perf_fast,
                      net_loader=None):
    """Build the anchor plan from the base checkpoint's persisted fixed-val stream,
    and compute+cache the base anchor losses ONCE per snapshot. Returns None when
    the checkpoint has no val_stream or dev.bin is absent (the anchor block then
    stays not_scheduled).

    ``net_loader`` (Depth-2 Part 2, optional): a zero-arg ``() -> (net, extra)``
    callable used INSTEAD of ``load_base(ckpt, spec, device=device)`` to
    materialise the anchor net. When ``None`` (default) the function is
    BYTE-IDENTICAL to today's behaviour -- it calls ``load_base`` directly.
    The depth-2 grown path supplies a loader that wraps
    ``grown_base_builder.load_grown_base`` so the anchor plan / base losses
    are computed over the grown net."""
    from base_loader import DATA_DIR, load_base
    from evolutionai.data.corpus import MemmapCorpus
    from evolutionai.training.losses import CrossEntropyLoss

    dev_path = DATA_DIR / DEV_BIN_NAME
    if not dev_path.exists():
        return None
    if net_loader is None:
        net_base, extra = load_base(ckpt, spec, device=device)
    else:
        net_base, extra = net_loader()
    payload = extra.get("val_stream")
    if payload is None:
        return None
    dev = MemmapCorpus(dev_path, vocab_size=int(spec.vocab_size))
    dev.set_seq_len(int(spec.seq_len))
    plan = AS.build_anchor_plan(
        payload,
        base_checkpoint_sha256=sha,
        corpus_id=DEV_BIN_NAME,
        tokenizer_id=f"vocab{int(spec.vocab_size)}",
    )
    ctx = _AnchorCtx(plan, [], dev, CrossEntropyLoss(), device, perf_fast)
    cache = AS.base_cache_path(RESULTS, scale_profile.scale_path_id, sha)
    base_losses = AS.load_base_losses(cache, plan)
    if base_losses is None:
        base_losses = _score_net_over_anchors(net_base, ctx)
        AS.store_base_losses_atomic(cache, plan, base_losses)
    ctx.base_losses = base_losses
    return ctx


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _read_dataset(path: Path, *, generation_id: int | None = None):
    """Return (done_cells, rows_by_tier, foreign_ids) from an existing dataset
    (resume).

    Power-loss hardening: every row is fsync'd before the next append, so at most
    the FINAL line can be torn (a partial write interrupted by a crash). A torn
    trailing line is silently dropped -- resume then simply re-probes that one
    cell -- instead of raising on the exact failure this loop is hardening
    against.

    Generation isolation: ``done`` stays GLOBAL (append-only cells are never
    re-probed), but ``rows_by_tier`` -- the promotion/rescue input -- contains
    ONLY the requested generation's rows, so a later generation appended to the
    same dataset can never mix another generation's candidates into its
    promotion pools. ``foreign_ids`` is every candidate id belonging to OTHER
    generations (the seed-reuse guard)."""
    done: set[tuple[str, int, int]] = set()
    rows_by_tier: dict[int, list[dict]] = defaultdict(list)
    foreign_ids: set[str] = set()
    if not path.exists():
        return done, rows_by_tier, foreign_ids
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break  # torn last line from a crash mid-append -> drop, re-probe
            raise  # a torn line in the MIDDLE is real corruption -> surface it
        done.add((r["candidate_id"], int(r["tier"]), int(r["N"])))
        row_gen = int(r.get("generation_id", 0))
        if generation_id is None or row_gen == int(generation_id):
            rows_by_tier[int(r["tier"])].append(r)
        else:
            foreign_ids.add(str(r["candidate_id"]))
    return done, rows_by_tier, foreign_ids


def _validate_existing_artifacts(
    dataset_path: Path,
    manifest_path: Path,
    *,
    scale_path_id: str,
    base_checkpoint_sha256: str,
    ladder: tuple[tuple[int, int], ...],
    generation_id: int,
    rescue_enabled: bool,
) -> None:
    """Refuse to append rows from a different campaign identity.

    A missing manifest is allowed during a crash window because durable rows
    are the source of truth. When a manifest exists, its generation and policy
    must match exactly. Every existing row must still belong to the same base
    and scale family; historical rows with a stale descriptive ladder are not
    rewritten, but they cannot be silently mixed with a new family.
    """
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"existing manifest is unreadable: {manifest_path}") from exc
        if str(manifest.get("scale_path_id")) != str(scale_path_id):
            raise ValueError("existing manifest belongs to another scale path")
        if str(manifest.get("base_ckpt_sha256")) != str(base_checkpoint_sha256):
            raise ValueError("existing manifest belongs to another base checkpoint")
        manifest_ladder = tuple(
            (int(pair[0]), int(pair[1]))
            for pair in manifest.get("ladder", ())
            if isinstance(pair, (list, tuple)) and len(pair) == 2
        )
        if manifest_ladder != tuple(ladder):
            raise ValueError("existing manifest uses a different probe ladder")
        if int(manifest.get("generation_id", -1)) != int(generation_id):
            raise ValueError("existing manifest belongs to another generation")
        if bool(manifest.get("rescue_enabled", False)) != bool(rescue_enabled):
            raise ValueError("existing manifest uses a different rescue policy")

    if not dataset_path.is_file():
        return
    with dataset_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):
                    break
                raise ValueError(f"existing dataset has malformed line {line_number}")
            if str(row.get("scale_path_id")) != str(scale_path_id):
                raise ValueError("existing dataset contains another scale path")
            if str(row.get("base_ckpt_sha256")) != str(base_checkpoint_sha256):
                raise ValueError("existing dataset contains another base checkpoint")


def _write_manifest_atomic(path: Path, manifest: dict) -> None:
    """Write the manifest via temp-file + os.replace so a crash never leaves a
    half-written (unparseable) manifest. The manifest is the loadable, authoritative
    source of promotion decisions (rows carry promoted_to_next_tier=None)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _quantile_summary(values) -> dict | None:
    """Deterministic nearest-rank quantile summary of the finite values (or None
    when the pool is empty)."""
    xs = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not xs:
        return None

    def q(p: float) -> float:
        return xs[min(len(xs) - 1, max(0, round(p * (len(xs) - 1))))]

    return {
        "n": len(xs),
        "min": xs[0],
        "p25": q(0.25),
        "p50": q(0.50),
        "p75": q(0.75),
        "p90": q(0.90),
        "max": xs[-1],
    }


def _horizon_threshold_stats(rows_by_tier) -> dict:
    """Per-horizon clean vs quarantined distributions of the threshold-bearing
    signals (judge finding #8). gate_delta_eps/spike_bound were calibrated at
    N50 only; these logged distributions are the recalibration input for other
    horizons. gate_delta itself is measured at ATTACH TIME (before any training
    step) and is therefore horizon-independent by construction -- it is logged
    per horizon anyway so that claim stays empirically checkable."""
    out: dict[str, dict] = {}
    for tier in sorted(rows_by_tier):
        rows = rows_by_tier[tier]
        if not rows:
            continue
        N = int(rows[0].get("N", 0))

        def _vals(rows_subset, key):
            return [(r.get("features") or {}).get(key) for r in rows_subset]

        clean = [r for r in rows if not r.get("objective_broken", False)]
        quarantined = [r for r in rows if r.get("quarantined") is True]
        out[str(N)] = {
            "clean": {
                "gate_delta": _quantile_summary(_vals(clean, "gate_delta")),
                "max_loss_spike": _quantile_summary(_vals(clean, "max_loss_spike")),
                "island_grad_median": _quantile_summary(_vals(clean, "island_grad_median")),
            },
            "quarantined": {
                "gate_delta": _quantile_summary(_vals(quarantined, "gate_delta")),
                "max_loss_spike": _quantile_summary(_vals(quarantined, "max_loss_spike")),
            },
        }
    return out


def _build_manifest(
    *,
    generation_id,
    seed,
    ckpt,
    sha,
    device,
    batch,
    perf_fast,
    ladder,
    promote_k,
    gen,
    cands,
    rows_by_tier,
    stopped_early,
    dry_run,
    scale_profile,
    thresholds_path,
    thresholds_sha256,
    thresholds_version,
    lego_budget_effective=None,
    strata_by_tier=None,
    birth_ids=(),
    rescue_enabled=False,
) -> dict:
    """Assemble the manifest -- including promotions_per_tier recomputed PURELY
    from the logged rows, so it is correct whether written mid-run or at the end.
    Carries the full resolved scale block (rule ids, param_scale, intended budget)
    plus the EFFECTIVE Lego budget (floor raised to buildable) when the planner has
    resolved it."""
    n_rows = sum(len(v) for v in rows_by_tier.values())
    scale = scale_profile.metadata_fields()
    if lego_budget_effective is not None:
        scale["lego_budget_effective"] = lego_budget_effective
    ladder_tiers = {int(t) for t, _ in ladder}
    # Typed promotion decisions + outcome-blind audit membership per ENTERED tier
    # (task 7). Authoritative + resume-safe: recomputed purely from the rows, so
    # ``promotions_per_tier`` now reflects the actual audit+ranked policy, not a
    # bare top-k. The manifest is a typed decision record, not just an id list.
    decisions_per_tier: dict[int, Any] = {}
    audit_membership_per_tier: dict[int, Any] = {}
    promotions_per_tier: dict[int, Any] = {}
    for entered in sorted(ladder_tiers):
        if entered == 0:
            continue
        plan = promotion_plan_for(
            entered,
            order=[],
            rows_by_tier=rows_by_tier,
            ladder=ladder,
            promote_k=promote_k,
            seed=seed,
            strata_by_tier=strata_by_tier,
            birth_ids=birth_ids,
            rescue_enabled=rescue_enabled,
        )
        promotions_per_tier[entered - 1] = list(plan.promoted)
        decisions_per_tier[entered] = [plan.decisions[c].to_dict() for c in plan.promoted]
        if (
            plan.audit_quota > 0
            or plan.rescue_quota > 0
            or plan.rescue
            or plan.bottom
            or plan.birth
            or plan.birth_attrition
        ):
            # membership() carries audit + bottom + birth (incl. attrition) +
            # rescue cohorts -- the LADDER-2 birth-to-outcome ledger.
            audit_membership_per_tier[entered] = plan.membership()
    return {
        "generation_id": int(generation_id),
        "seed": int(seed),
        "base_ckpt": ckpt.name,
        "base_ckpt_sha256": sha,
        "thresholds": {
            "path": str(thresholds_path) if thresholds_path is not None else None,
            "sha256": thresholds_sha256,
            "version": thresholds_version,
        },
        "device": device,
        "batch": batch,
        "perf_fast": perf_fast,
        "scale": scale_profile.scale,  # numeric, kept top-level
        "scale_path_id": scale_profile.scale_path_id,
        "scale_meta": scale,  # full resolved block
        "ladder": [list(t) for t in ladder],
        "promote_k": promote_k,
        "generator_version": gen["generator_version"],
        "generated": len(cands),
        "rejects": len(gen["rejects"]),
        "attempts": gen["attempts"],
        "rows_per_tier": {int(t): len(rows_by_tier.get(t, [])) for t, _ in ladder},
        # LADDER-2 birth-to-outcome ledger root: membership fixed at generation
        # birth; per-tier attrition lives in audit_membership_per_tier.
        "birth_audit": {"k": len(list(birth_ids)), "members": list(birth_ids)},
        "strata_by_tier": {int(t): dict(s) for t, s in (strata_by_tier or {}).items()},
        "promotions_per_tier": promotions_per_tier,
        "promotion_decisions_per_tier": decisions_per_tier,
        "audit_membership_per_tier": audit_membership_per_tier,
        "horizon_threshold_stats": _horizon_threshold_stats(rows_by_tier),
        "rescue_quota": PP.RESCUE_QUOTA if rescue_enabled else 0,
        "rescue_enabled": bool(rescue_enabled),
        "recovery_criterion_id": M.RECOVERY_CRITERION_ID,
        "total_rows": n_rows,
        "stopped_early": stopped_early,
        "dry_run": bool(dry_run),
    }


def _safety_ok(tel: dict, flags: dict, thr) -> bool:
    """Tier-0 hard safety: pass only if NO objective breakage."""
    brk, _f, _r = M.objective_broken(tel, thr)
    return not brk


def resolve_thresholds(*, dry_run: bool, thresholds_path, scale_profile):
    """Resolve the objective thresholds before any checkpoint or model work.

    Real data collection is forbidden without an explicit calibration artifact.
    Non-reference scales additionally require the scale path id in the artifact's
    version string, preventing a scale-10 calibration from being silently reused
    on scale 1.
    """
    if thresholds_path is None:
        if dry_run:
            return M.RuleThresholds()
        raise ValueError(
            "real collection requires a calibrated thresholds_path for the "
            f"{scale_profile.scale_path_id} base"
        )
    thresholds = M.RuleThresholds.load(thresholds_path)
    if (
        not SPR.is_reference(scale_profile.scale)
        and scale_profile.scale_path_id not in thresholds.version
    ):
        raise ValueError(
            f"threshold artifact version {thresholds.version!r} is not stamped for "
            f"{scale_profile.scale_path_id}"
        )
    return thresholds


def _validate_threshold_provenance(path: Path, scale_profile, checkpoint_sha: str) -> None:
    """Require a completed v2 calibration bound to this exact base snapshot."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    calibration = raw.get("calibration")
    if not isinstance(calibration, dict):
        raise ValueError("threshold artifact has no calibration provenance; recalibrate")
    if calibration.get("schema_version") != CALIBRATION_SCHEMA_VERSION:
        raise ValueError("threshold artifact uses an obsolete calibration schema; recalibrate")
    if calibration.get("qualified") is not True:
        raise ValueError("threshold artifact is not qualified for collection")
    if calibration.get("scale_path_id") != scale_profile.scale_path_id:
        raise ValueError("threshold artifact belongs to another scale")
    if calibration.get("base_ckpt_sha256") != checkpoint_sha:
        raise ValueError("threshold artifact belongs to another base checkpoint")
    telemetry_path = Path(str(calibration.get("telemetry_path", "")))
    if not telemetry_path.is_file() or _sha256(telemetry_path) != calibration.get(
        "telemetry_sha256"
    ):
        raise ValueError("threshold artifact telemetry is missing or has changed")


# --------------------------------------------------------------------------
# Scale-aware base spec + generation (the pilot wiring: generation, the arch
# guard, and the base ckpt below are all driven from scale_profile.arch -- NOT
# the frozen dim448 BASE_RUN_SPEC -- so a non-reference scale builds its OWN
# architecture instead of stamping its id onto a dim448 model).
# --------------------------------------------------------------------------


def _base_spec_for(scale_profile):
    """Return the exact scale-training architecture used for collection.

    ``train_scaled_base.scaled_spec`` is the single experiment-lane resolver for
    the base architecture and optimization defaults. Probe batch geometry is
    intentionally separate: calibration and collection use
    ``SPR.probe_micro_batch_for`` because a grown candidate consumes
    more VRAM than the frozen base alone.
    """
    resolved, spec = scaled_spec(scale_profile.scale)
    if resolved.arch != scale_profile.arch:
        raise ValueError("scale profile drift between campaign and training-spec resolution")
    return spec


def _arch_of(spec) -> ArchTarget:
    return ArchTarget(
        dim=spec.dim,
        n_layers=spec.n_layers,
        n_heads=spec.n_heads,
        head_dim=spec.head_dim,
        ffn_mult=spec.ffn_mult,
        factorized_emb_rank=spec.factorized_emb_rank,
        seq_len=spec.seq_len,
    )


def resolve_generation(
    scale_profile,
    *,
    base_spec=None,
    target_candidates: int = 200,
    max_attempts: int = 2000,
    seed: int = 0,
):
    """Resolve (base_spec, GeneratorConfig, generation, lego-budget plan) for a scale.

    `base_spec` defaults to the profile's own arch; pass an explicit one ONLY to
    exercise the guard (e.g. dim448 BASE_RUN_SPEC + the pilot profile MUST raise).
    The scaled Lego budget comes from the planner's EFFECTIVE band (floor raised to
    the smallest buildable island at this width). For the reference scale this
    reproduces the historical GeneratorConfig field-for-field, so the seed-0
    candidate set is unchanged."""
    if base_spec is None:
        base_spec = _base_spec_for(scale_profile)

    # Cross-scale integrity guard: the arch generation + the base ckpt use MUST equal
    # the profile's arch, or we would stamp the profile id / lego_param_frac onto a
    # DIFFERENT architecture -- exactly the mislabeled cross-scale data this system
    # exists to prevent. Compare the WHOLE ArchTarget (not just dim), so a same-dim /
    # different-depth-or-rank mismatch cannot slip through.
    spec_arch = _arch_of(base_spec)
    if scale_profile.arch != spec_arch:
        diffs = {
            k: (getattr(scale_profile.arch, k), getattr(spec_arch, k))
            for k in ArchTarget.__dataclass_fields__
            if getattr(scale_profile.arch, k) != getattr(spec_arch, k)
        }
        raise ValueError(
            f"scale {scale_profile.scale} ({scale_profile.scale_path_id}) arch != the "
            f"base_spec arch that generation + the base ckpt are wired to (profile,spec "
            f"diffs: {diffs}). Running would stamp {scale_profile.scale_path_id} onto the "
            f"wrong architecture (mislabeled cross-scale data). Build the base from "
            f"scale_profile.arch (dim{scale_profile.arch.dim})."
        )

    # Scaled Lego budget (lazy import: pulls the heavy base builder).
    import scale_planner as _SPL

    plan = _SPL.plan_lego_budget(scale_profile, int(scale_profile.built_param_count))
    gen_cfg = RL.config_for_scale(
        dim=scale_profile.arch.dim,
        depth_range=scale_profile.lego_depth_range,
        hyper_port_range=scale_profile.hyper_port_count_range,
        n_base_blocks=scale_profile.arch.n_layers,
        lego_param_min=plan["effective_min_lego_params"],
        lego_param_max=plan["effective_max_lego_params"],
        target_candidates=target_candidates,
        max_attempts=max_attempts,
        seed=seed,
    )
    gen = RL.generate(gen_cfg, base_spec=base_spec)
    return base_spec, gen_cfg, gen, plan


def _load_seen_signatures(path: Path) -> list[tuple]:
    """The reference (seed-0) run's (attention, ffn, norm) signature multiset -- used
    only to split pilot coverage into `random` (seen) vs `least_seen` (unseen). Missing
    file -> empty (every candidate then reads as least_seen, still coverage). Tolerates
    a torn trailing line, matching the dataset reader."""
    if not path.exists():
        return []
    sigs: list[tuple] = []
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise
        sigs.append(CM.signature(r.get("generator_metadata", {})))
    return sigs


def _resolve_out_names(scale_profile, out_name, manifest_name, generation_id: int = 0):
    """Default output paths are DERIVED from the numeric scale (scale_path_id) so a
    non-reference run CANNOT append to the frozen reference dataset -- the real seed-0
    byte-identity guard. Only the reference (scale == 10) keeps the historical flat file
    names for resume continuity; every other scale writes under scale_<id>/.

    The DATASET is one shared append-only file across generations; the MANIFEST
    (whole-generation promotion record) is per-generation, so generation 1's
    atomic rewrite can never clobber generation 0's decision record."""
    suffix = f"_gen{int(generation_id)}" if int(generation_id) != 0 else ""
    if SPR.is_reference(scale_profile.scale):
        return (
            out_name or "autonomous_growth_dataset.jsonl",
            manifest_name or f"autonomous_growth_manifest{suffix}.json",
        )
    pid = scale_profile.scale_path_id
    return (out_name or f"{pid}/dataset.jsonl", manifest_name or f"{pid}/manifest{suffix}.json")


def _render_cli_artifact_name(template: str | None, generation_id: int) -> str | None:
    """Render an optional CLI artifact template without changing legacy callers.

    ``{generation}`` is the only supported placeholder. A shared dataset may
    be reused across generations, but each generation needs its own manifest.
    """
    if template is None:
        return None
    return str(template).replace("{generation}", str(int(generation_id)))


def _resolve_ckpt_dir(scale_profile, base_ckpt_dir):
    """The reference (scale == 10) grows from runs/base/main; every other scale grows
    from its OWN run dir (runs/base/scale_<id>) -- NEVER runs/base/main, which holds the
    frozen 57M reference."""
    if base_ckpt_dir is not None:
        return Path(base_ckpt_dir)
    if SPR.is_reference(scale_profile.scale):
        return RA.resolve_reference_checkpoint().parent
    return Path(f"runs/base/{scale_profile.scale_path_id}/checkpoints")


def run(
    *,
    target_candidates: int = 200,
    seed: int = 0,
    max_attempts: int = 2000,
    ladder=TIERS,
    device: str = "cpu",
    generation_id: int = 0,
    out_name: str | None = None,
    manifest_name: str | None = None,
    base_spec=None,
    base_ckpt_dir=None,
    grown_base_ckpt: Path | str | None = None,
    promote_k: dict | None = None,
    max_wall_time_hours: float | None = None,
    thresholds_path=None,
    scale=SPR.REFERENCE_SCALE,
    scale_profile=None,
    dry_run: bool = True,
    rescue_enabled: bool = False,
) -> int:
    # `scale` is the numeric source of truth; `scale_profile` is an optional pre-resolved
    # override (used by tests). resolve_scale builds + counts a non-anchor arch.
    if scale_profile is None:
        scale_profile = SPR.resolve_scale(scale)
    promote_k = promote_k or CS.promotion_counts(target_candidates)
    thr = resolve_thresholds(
        dry_run=dry_run,
        thresholds_path=thresholds_path,
        scale_profile=scale_profile,
    )

    # Scale-aware generation + the cross-scale arch guard (raises on a wrong-arch
    # base_spec). `spec` below is the profile's OWN arch spec, threaded through the
    # base load, the probe batch, provenance and generation.
    spec, gen_cfg, gen, budget_plan = resolve_generation(
        scale_profile,
        base_spec=base_spec,
        target_candidates=target_candidates,
        max_attempts=max_attempts,
        seed=seed,
    )
    out_name, manifest_name = _resolve_out_names(
        scale_profile, out_name, manifest_name, generation_id
    )
    threshold_artifact = Path(thresholds_path) if thresholds_path is not None else None
    threshold_sha = _sha256(threshold_artifact) if threshold_artifact is not None else None

    if device == "cuda":
        err = _mamba2_fused_preflight()
        if err is not None:
            print(f"autonomous_data_loop: {err}")
            return 5

    perf_fast = resolve_perf_fast(device, spec)
    batch = SPR.probe_micro_batch_for(scale_profile.scale) if device == "cuda" else CPU_PROBE_BATCH
    # Bare path: retain the original checkpoint resolution and direct loader
    # calls. The grown path is a deliberate opt-in and must not require a bare
    # checkpoint to be present.
    if grown_base_ckpt is None:
        ckpt = resolve_base_ckpt(_resolve_ckpt_dir(scale_profile, base_ckpt_dir))
        sha = _sha256(ckpt)
        net_loader = None
    else:
        from grown_base_source import resolve_probe_base

        net_loader, ckpt, sha, _source = resolve_probe_base(
            spec=spec, grown_base_ckpt=grown_base_ckpt, device=device,
        )
    if not dry_run:
        if threshold_artifact is None:
            raise AssertionError("real collection reached provenance validation without thresholds")
        _validate_threshold_provenance(threshold_artifact, scale_profile, sha)

    cands = {c.candidate_id: c for c in gen["accepted"]}
    order = [c.candidate_id for c in gen["accepted"]]

    # LADDER-2: per-tier strata quotas + the birth-random stream, both fixed
    # BEFORE any outcome exists (seeded; resume reproduces identical members).
    strata_by_tier = CS.strata_counts(len(order) or target_candidates)
    birth_ids = PP.birth_audit_draw(order, CS.BIRTH_AUDIT_K, seed=seed)

    # candidate_source provenance (coverage-heavy / predictor-light, task 5). The
    # predictor hook is OFF for the first pilot generation -- the most conservative
    # "don't let the 57M predictor dominate" choice (0% predictor, within the <=30%
    # ceiling). least_seen = a (attn,ffn,norm) signature the reference run never drew.
    seen_sigs = _load_seen_signatures(RESULTS / "autonomous_growth_dataset.jsonl")
    sources = CM.assign_sources(
        [cands[cid] for cid in order],
        policy=scale_profile.candidate_mix_policy,
        seen_signatures=seen_sigs,
        predictor_ranker=None,
    )
    source_counts = {
        source: sum(value == source for value in sources.values())
        for source in set(sources.values())
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / out_name
    manifest_path = RESULTS / manifest_name
    out.parent.mkdir(parents=True, exist_ok=True)  # scale_<id>/ subdir if any
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    _validate_existing_artifacts(
        out,
        manifest_path,
        scale_path_id=scale_profile.scale_path_id,
        base_checkpoint_sha256=sha,
        ladder=tuple(ladder),
        generation_id=int(generation_id),
        rescue_enabled=bool(rescue_enabled),
    )
    done, rows_by_tier, foreign_ids = _read_dataset(out, generation_id=generation_id)
    # Seed-reuse guard: a candidate id encodes its generator seed, so an id that
    # already belongs to ANOTHER generation means this generation reuses that
    # seed -- its cells would be skipped as "done" and silently never probed.
    seed_clash = foreign_ids.intersection(c.candidate_id for c in gen["accepted"])
    if seed_clash:
        raise ValueError(
            f"generation {generation_id} reuses candidate ids already logged by "
            f"another generation (e.g. {sorted(seed_clash)[:3]}); use a distinct "
            f"--seed per generation"
        )
    t0 = time.perf_counter()
    stopped_early = False

    # Fixed-anchor retention context: built ONCE from the base snapshot's persisted
    # fixed-val stream. A REAL collection (dry_run=False) MUST measure retention, so
    # missing anchor infrastructure is a hard error before any probing -- never a
    # silent skip. Dry runs (tests) build no context; the anchor block then stays a
    # typed not_scheduled placeholder (allowed only for dry_run rows).
    anchor_ctx = None
    if not dry_run:
        if net_loader is None:
            anchor_ctx = _setup_anchor_ctx(
                ckpt, spec, sha, scale_profile, device=device, perf_fast=perf_fast
            )
        else:
            anchor_ctx = _setup_anchor_ctx(
                ckpt, spec, sha, scale_profile, device=device, perf_fast=perf_fast,
                net_loader=net_loader,
            )
        if anchor_ctx is None:
            raise ValueError(
                "real collection requires the fixed-anchor retention suite, but the "
                "base checkpoint has no persisted val_stream or dev.bin is absent -- "
                "refusing to start a campaign without retention labels"
            )

    # EFFECTIVE Lego budget (floor raised to buildable) -- reuse the plan already
    # resolved by resolve_generation (no second base build). Metadata only.
    lego_budget_effective = {
        "min": budget_plan["effective_min_lego_params"],
        "max": budget_plan["effective_max_lego_params"],
        "floor_raised": budget_plan["floor_raised"],
        "depth_range_honored": budget_plan["depth_range_honored"],
    }

    def _flush_manifest() -> None:
        _write_manifest_atomic(
            manifest_path,
            _build_manifest(
                generation_id=generation_id,
                seed=seed,
                ckpt=ckpt,
                sha=sha,
                device=device,
                batch=batch,
                perf_fast=perf_fast,
                ladder=ladder,
                promote_k=promote_k,
                gen=gen,
                cands=cands,
                rows_by_tier=rows_by_tier,
                stopped_early=stopped_early,
                dry_run=dry_run,
                scale_profile=scale_profile,
                thresholds_path=threshold_artifact,
                thresholds_sha256=threshold_sha,
                thresholds_version=thr.version,
                lego_budget_effective=lego_budget_effective,
                strata_by_tier=strata_by_tier,
                birth_ids=birth_ids,
                rescue_enabled=rescue_enabled,
            ),
        )

    for tier, N in ladder:
        if stopped_early:
            break
        # Typed promotion plan for entering this tier (strata + birth + rescue),
        # recomputed purely from the durable prev-tier rows -> resume yields the
        # same membership.
        plan = promotion_plan_for(
            tier,
            order=order,
            rows_by_tier=rows_by_tier,
            ladder=ladder,
            promote_k=promote_k,
            seed=seed,
            strata_by_tier=strata_by_tier,
            birth_ids=birth_ids,
            rescue_enabled=rescue_enabled,
        )
        anchor_scorer = None
        if anchor_ctx is not None and int(N) in CS.ANCHOR_HORIZONS:
            anchor_scorer = lambda net: _score_net_over_anchors(net, anchor_ctx, tolerant=True)  # noqa: E731,B023
        for cid in plan.promoted:
            if (cid, tier, N) in done:
                continue
            if (
                max_wall_time_hours is not None
                and (time.perf_counter() - t0) > max_wall_time_hours * 3600
            ):
                stopped_early = True
                break
            gc = cands[cid]
            wrapped = Candidate(cid, "reasonable", gc.spec)
            # N1000 tier: persist the final grown net (LADDER-2 extreme-horizon
            # artifact) next to the dataset, sha256-stamped into the row.
            ckpt_out = None
            if int(N) >= 1000 and not dry_run:
                ckpt_dir_out = out.parent / "n1000_checkpoints" / f"gen{int(generation_id)}"
                ckpt_dir_out.mkdir(parents=True, exist_ok=True)
                ckpt_out = ckpt_dir_out / f"{cid}.pt"
            if net_loader is None:
                tel, extra = _evaluate(
                    wrapped,
                    ckpt,
                    N,
                    spec,
                    device,
                    batch,
                    anchor_scorer=anchor_scorer,
                    checkpoint_path=ckpt_out,
                )
            else:
                tel, extra = _evaluate(
                    wrapped,
                    ckpt,
                    N,
                    spec,
                    device,
                    batch,
                    anchor_scorer=anchor_scorer,
                    checkpoint_path=ckpt_out,
                    net_loader=net_loader,
                )
            brk, flags, reason = M.objective_broken(tel, thr)
            hard_broken, quarantined = M.classify_broken(flags)
            recovery = M.recovery_criterion(tel, thr, flags)
            feats = M.all_features(tel, broken=flags)
            # HARD breakage is a loser; SOFT-only breakage (gate shock /
            # transient spike) is quarantined: logged, excluded from ranked
            # selection, but rescue-eligible (council 2026-07-12).
            outcome = (
                "loser_objective"
                if hard_broken
                else (
                    "quarantined_shock"
                    if quarantined
                    else ("survived_safety" if tier == 0 else "probed")
                )
            )
            dec = plan.decisions[cid]
            # Typed retention observation: measured ONLY at anchor horizons with a
            # candidate anchor score (GPU path); otherwise a not_scheduled block.
            anchor_obs = None
            cand_anchor = tel.get("anchor_candidate_losses")
            if anchor_ctx is not None and int(N) in CS.ANCHOR_HORIZONS:
                if cand_anchor is not None:
                    anchor_obs = AS.anchor_observation(
                        anchor_ctx.plan,
                        anchor_ctx.base_losses,
                        cand_anchor,
                        horizon=int(N),
                        evaluated_at_stage=CS.stage_for_n(int(N)).name.lower(),
                    )
                elif flags.get("diverge"):
                    # non-finite anchor loss AND the candidate is flagged diverge:
                    # a typed not_measured_diverged block (consistent labels). An
                    # infrastructure error (OOM / data fault) never reaches here --
                    # candidate_anchor_losses re-raises it, stopping the campaign.
                    anchor_obs = AS.not_measured_diverged_observation(
                        anchor_ctx.plan,
                        int(N),
                        reason="candidate anchor loss non-finite (diverged)",
                    )
                else:
                    # non-finite anchor but the CRN telemetry did NOT flag diverge:
                    # the labels disagree. Stop rather than silently mislabel a clean
                    # candidate as diverged.
                    raise ValueError(
                        f"candidate {cid} produced a non-finite anchor loss at N={N} "
                        f"but was not flagged diverge -- inconsistent retention label, "
                        f"refusing to continue"
                    )
            sample = {
                **_provenance(
                    ckpt, extra, spec, device, batch_size=batch, perf_fast=perf_fast, sha256=sha
                ),
                **scale_profile.metadata_fields(
                    island_params=gc.metadata.get("trainable_param_count")
                ),
                "candidate_id": cid,
                "architecture_hash": gc.architecture_hash,
                # Provenance of WHY this candidate is in the set (task 5/7): random /
                # least_seen / predictor_suggested. Plus the EFFECTIVE Lego budget
                # (floor-raised band) alongside the intended band metadata_fields adds.
                "candidate_source": sources.get(cid, CM.SOURCE_RANDOM),
                "lego_budget_effective": lego_budget_effective,
                # DISTINCT seeds (task 6): the generator seed is not copied into the
                # base-training / anchor seeds -- a missing one is typed-unavailable.
                "generator_seed": int(seed),
                "base_training_seed": extra.get("base_training_seed"),
                "anchor_plan_seed": (
                    anchor_ctx.plan.fixed_stream_seed if anchor_ctx is not None else None
                ),
                "vocab_size": int(spec.vocab_size),
                "generation_id": int(generation_id),
                "tier": int(tier),
                "N": int(N),
                "lego_spec": {
                    "name": gc.spec.name,
                    "layers": [dict(x) for x in gc.spec.layers],
                    "hyper_ports": list(gc.spec.hyper_ports),
                    "gate_type": gc.spec.gate_type,
                },
                "generator_metadata": gc.metadata,
                "probe": tel,
                "features": feats,
                "cost": tel.get("cost"),
                "broken": flags,
                "objective_broken": brk,
                # Severity split (schema v5): objective_broken stays "any flag"
                # for back-compat; hard_broken/quarantined are the typed split
                # the promotion + rescue lanes actually consume.
                "hard_broken": hard_broken,
                "quarantined": quarantined,
                # Pre-registered joint shock-recovery verdict (criterion id
                # inside). The N50+ value of rescue members gates their
                # continuation to deeper horizons.
                "recovery": recovery,
                "outcome": outcome,
                # Promotion is a WHOLE-TIER decision unknown when this single row is
                # appended, so it stays null on the row. The authoritative, loadable
                # promotion set is the manifest's promotions_per_tier (recomputed
                # purely from rows). Persisting the row FIRST is the power-loss fix:
                # a crash loses at most this one in-flight candidate, never a tier.
                "promoted_to_next_tier": None,
                "promotion_reason": None,
                "dry_run": bool(dry_run),
            }
            sample = CS.enrich_row(
                sample,
                selection_policy_id=SELECTION_POLICY_ID,
                candidate_pool_size=len(cands),
                source_quota=source_counts.get(sources.get(cid, CM.SOURCE_RANDOM), 0),
                selection_reason=dec.selection_reason,
                selected_for_horizon=int(N),
                eligible_pool_size=dec.eligible_pool_size,
                audit_quota=dec.audit_quota,
                selection_probability=dec.selection_probability,
                probability_origin=dec.probability_origin,
                confirmatory_cohort_member=dec.is_audit,
                excluded_from_fit=dec.is_audit,
                decision_input_horizon=dec.decision_input_horizon,
                anchor_observation=anchor_obs,
            )
            valid, invalid_reason = CS.validate_row(sample)
            if not valid:
                raise ValueError(f"rich campaign row invalid: {invalid_reason}")
            # DURABLE append FIRST (fsync'd), then make it visible in-memory.
            L.append_row(out, sample)
            rows_by_tier[tier].append(sample)
            done.add((cid, tier, N))
            print(f"  tier{tier} N={N:<4} gen{generation_id} {cid} {outcome} {reason}", flush=True)

        # Tier complete: refresh the manifest (atomic) so promotions_per_tier for
        # this tier is durable. Correctness does not depend on this -- a resume
        # recomputes promotions from the rows regardless -- it is cheap insurance.
        _flush_manifest()

    _flush_manifest()
    n_rows = sum(len(v) for v in rows_by_tier.values())
    rows_per_tier = {int(t): len(rows_by_tier.get(t, [])) for t, _ in ladder}
    print(f"\n# dataset -> {out}  ({n_rows} rows)  manifest -> {manifest_name}")
    print(
        f"# generated {len(cands)} candidates ({len(gen['rejects'])} budget-rejected), "
        f"rows/tier={rows_per_tier}, stopped_early={stopped_early}"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan or manually execute a scale-aware growth-data campaign."
    )
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--target-candidates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generation-id", type=int, default=0)
    parser.add_argument(
        "--generations",
        type=int,
        default=1,
        help="run this many consecutive generations back-to-back; generation g "
        "uses seed+g / generation_id+g and its own manifest, all appending "
        "to the shared per-scale dataset",
    )
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--thresholds-path", default=None)
    parser.add_argument(
        "--grown-base-ckpt",
        default=None,
        help="DEPTH-2 OPT-IN. Path to a grown-base checkpoint written by "
        "``grown_base_builder.build_grown_base`` (a base + committed lego). When "
        "supplied, the factory probes a SECOND candidate lego on top of the "
        "committed lego (depth-2 collection). DEFAULT: None -- bare-base path "
        "BYTE-IDENTICAL to the pre-Depth-2 factory. Never set this on a "
        "production campaign until a deliberate depth-2 restart is approved.",
    )
    parser.add_argument(
        "--out-name",
        default=None,
        help="optional dataset path relative to results/; useful for a fresh campaign lane",
    )
    parser.add_argument(
        "--manifest-name",
        default=None,
        help="optional manifest path relative to results/; use {generation} in --auto mode",
    )
    parser.add_argument("--max-wall-time-hours", type=float, default=None)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run probes; without this flag the command only prints the resolved plan",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="fully autonomous continuous collection: derive the generation to "
        "run from the dataset itself (resume the newest one, then keep "
        "starting fresh generations forever, seed == generation_id). The "
        "SAME command always continues exactly where the last run stopped; "
        "--seed/--generation-id/--generations are ignored.",
    )
    rescue_group = parser.add_mutually_exclusive_group()
    rescue_group.add_argument(
        "--enable-rescue",
        action="store_true",
        help="explicitly enable the historical quarantine-rescue lane; this "
        "adds rows outside the final factory budget",
    )
    rescue_group.add_argument(
        "--disable-rescue",
        action="store_true",
        help="explicitly keep the historical quarantine-rescue lane disabled",
    )
    return parser


def _existing_generations(dataset_path: Path) -> list[int]:
    """Generation ids present in the dataset (tolerates a torn last line)."""
    if not dataset_path.exists():
        return []
    gens: set[int] = set()
    lines = [ln for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for i, line in enumerate(lines):
        try:
            gens.add(int(json.loads(line).get("generation_id", 0)))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise
    return sorted(gens)


def _generation_version_mismatch(dataset_path: Path, generation_id: int) -> str | None:
    """Return the stale generator version logged for ``generation_id``, else None.

    A generation's candidate set is re-minted from (seed, generator) on every
    start, so a generator-pool change between runs would remint a DIFFERENT
    set and mix two populations inside one generation. Auto mode therefore
    never CONTINUES a partial generation across a generator-version change --
    it seals the partial generation and starts the next id (see the auto
    branch). Tolerates a torn trailing line like every other dataset reader.
    """
    if not dataset_path.exists():
        return None
    live = str(RL.GENERATOR_VERSION)
    stale: set[str] = set()
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("generation_id") != generation_id:
            continue
        version = str((row.get("generator_metadata") or {}).get("generator_version"))
        if version != live:
            stale.add(version)
    return sorted(stale)[0] if stale else None


def _seal_stale_generation(
    manifest_path: Path,
    dataset_path: Path,
    generation_id: int,
    stale_version: str,
) -> None:
    """Seal a version-orphaned partial generation: ``stopped_early=True`` with
    the ACTUAL per-tier row counts, so the audit reads it as a deliberate stop
    instead of a permanent count mismatch. Rows are NOT quarantined -- the
    completed tiers remain valid observations.
    """
    manifest: dict = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
    counts_by_n: dict[str, int] = {}
    total = 0
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("generation_id") != generation_id:
            continue
        total += 1
        counts_by_n[str(row.get("N"))] = counts_by_n.get(str(row.get("N")), 0) + 1
    ladder = manifest.get("ladder") or ()
    n_to_tier = {str(int(n)): str(int(tier)) for tier, n in ladder}
    rows_per_tier = {
        n_to_tier[n_key]: count for n_key, count in counts_by_n.items() if n_key in n_to_tier
    }
    manifest.update(
        generation_id=int(generation_id),
        stopped_early=True,
        seal_reason=(
            f"generator version changed under a partial generation "
            f"(rows v{stale_version} vs live v{RL.GENERATOR_VERSION}); "
            "sealed instead of reminting a different candidate set"
        ),
        total_rows=int(total),
    )
    if rows_per_tier:
        manifest["rows_per_tier"] = rows_per_tier
    _write_manifest_atomic(manifest_path, manifest)


def _generation_complete(
    manifest_path: Path,
    dataset_path: Path | None = None,
) -> bool:
    """Return whether auto mode may advance without skipping durable rows.

    When a dataset path is supplied, the manifest's per-tier counts are checked
    against the append-only rows for this generation. This closes the crash
    window where rows were fsync'd but the last manifest rewrite never happened.
    """
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if manifest.get("stopped_early") is not False:
        return False
    ladder = manifest.get("ladder") or ()
    rows_per_tier = manifest.get("rows_per_tier") or {}
    if not ladder or not rows_per_tier:
        return False
    expected_tiers = {str(int(tier)) for tier, _ in ladder}
    present_tiers = {str(key) for key in rows_per_tier}
    if not expected_tiers.issubset(present_tiers):
        return False
    if dataset_path is None:
        return True
    generation_id = int(manifest.get("generation_id", -1))
    actual: dict[str, int] = {str(tier): 0 for tier, _ in ladder}
    try:
        with dataset_path.open(encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        return False
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            # A torn final append is resumable, not complete. A malformed line
            # in the middle is also not evidence that the generation finished.
            return False
        if int(row.get("generation_id", -1)) != generation_id:
            continue
        tier = str(int(row.get("tier", -1)))
        if tier in actual:
            actual[tier] += 1
    return all(int(rows_per_tier.get(tier, -1)) == count for tier, count in actual.items())


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    profile = SPR.resolve_scale(args.scale)
    budget = SPR.training_budget_for(profile)
    promotions = CS.promotion_counts(args.target_candidates)
    out_name, manifest_name = _resolve_out_names(profile, None, None)
    if args.out_name is not None:
        out_name = args.out_name
    rendered_manifest = _render_cli_artifact_name(args.manifest_name, 0)
    if rendered_manifest is not None:
        manifest_name = rendered_manifest
    ckpt_dir = None if args.grown_base_ckpt is not None else _resolve_ckpt_dir(profile, None)
    max_attempts = args.max_attempts or max(args.target_candidates * 10, 2_000)

    print(
        f"# scale={profile.scale} path={profile.scale_path_id} status={profile.validation_status}"
    )
    print(
        f"# arch=dim{profile.arch.dim}/L{profile.arch.n_layers}/"
        f"heads{profile.arch.n_heads}/rank{profile.arch.factorized_emb_rank} "
        f"built_params={profile.built_param_count:,}"
    )
    print(
        f"# base_training target={budget.target_tokens:,} "
        f"min={budget.min_tokens_before_freeze:,} "
        f"window={budget.saturation_window_tokens:,}"
    )
    print(
        f"# candidates={args.target_candidates} promotions={promotions} max_attempts={max_attempts}"
    )
    if ckpt_dir is None:
        print(f"# grown_base_ckpt={args.grown_base_ckpt}")
    else:
        print(f"# checkpoints={ckpt_dir}")
    print(f"# dataset={RESULTS / out_name}")
    print(f"# manifest={RESULTS / manifest_name}")

    if not args.execute:
        print("# PLAN ONLY: pass --execute with --thresholds-path to start probing.")
        return 0
    if args.thresholds_path is None:
        raise ValueError("--execute requires --thresholds-path")
    if int(args.generations) < 1:
        raise ValueError("--generations must be >= 1")
    if args.auto and args.manifest_name is not None and "{generation}" not in args.manifest_name:
        raise ValueError(
            "--auto with --manifest-name requires the {generation} placeholder "
            "so completed manifests cannot overwrite one another"
        )

    # Consecutive generations share ONE wall-time budget (measured here, not per
    # run): when the budget runs out mid-generation, run() stops at a durable
    # row boundary and the NEXT invocation of the same command resumes exactly
    # there -- the remaining generations simply never start.
    t0 = time.perf_counter()

    def _remaining_hours() -> float | None:
        if args.max_wall_time_hours is None:
            return None
        return args.max_wall_time_hours - (time.perf_counter() - t0) / 3600.0

    def _run_generation(gen_id: int, seed: int, remaining: float | None) -> int:
        print(f"\n# === generation {gen_id} (seed {seed}) ===")
        return run(
            target_candidates=args.target_candidates,
            seed=seed,
            max_attempts=max_attempts,
            device=args.device,
            generation_id=gen_id,
            max_wall_time_hours=remaining,
            thresholds_path=args.thresholds_path,
            scale=profile.scale,
            out_name=args.out_name,
            manifest_name=_render_cli_artifact_name(args.manifest_name, gen_id),
            grown_base_ckpt=args.grown_base_ckpt,
            dry_run=False,
            rescue_enabled=args.enable_rescue,
        )

    if args.auto:
        # FULLY AUTONOMOUS continuous collection (LADDER-2): the generation to
        # run is DERIVED from the dataset -- resume the newest generation (a
        # completed one is a cheap no-op pass), then keep starting fresh ones
        # forever with seed == generation_id. The SAME command line therefore
        # always continues exactly where the previous process stopped; nothing
        # to edit between restarts. Stops only on kill / wall-time budget.
        dataset_name = args.out_name or out_name
        gens = _existing_generations(RESULTS / dataset_name)
        gen_id = max(gens) if gens else 0
        current_manifest_name = _render_cli_artifact_name(args.manifest_name, gen_id)
        if current_manifest_name is None:
            current_manifest_name = _resolve_out_names(profile, None, None, gen_id)[1]
        current_manifest = RESULTS / current_manifest_name
        if gens and _generation_complete(
            current_manifest,
            RESULTS / dataset_name,
        ):
            gen_id += 1
        elif gens:
            stale = _generation_version_mismatch(RESULTS / dataset_name, gen_id)
            if stale is not None:
                print(
                    f"# AUTO mode: generation {gen_id} rows were minted by "
                    f"generator v{stale} but the live generator is "
                    f"v{RL.GENERATOR_VERSION}; sealing the partial generation "
                    f"(stopped_early) and starting generation {gen_id + 1} "
                    "fresh -- resuming would remint a DIFFERENT candidate set "
                    "and mix two populations in one generation."
                )
                _seal_stale_generation(
                    current_manifest,
                    RESULTS / dataset_name,
                    gen_id,
                    stale,
                )
                gen_id += 1
        print(
            f"# AUTO mode: dataset has generations {gens or 'none'}; "
            f"continuing from generation {gen_id} (seed == generation_id)"
        )
        while True:
            remaining = _remaining_hours()
            if remaining is not None and remaining <= 0:
                print("# wall-time budget exhausted; auto loop stopping")
                return 0
            rc = _run_generation(gen_id, gen_id, remaining)
            if rc != 0:
                return rc
            gen_id += 1

    for offset in range(int(args.generations)):
        remaining = _remaining_hours()
        if remaining is not None and remaining <= 0:
            print("# wall-time budget exhausted; later generations not started")
            break
        rc = _run_generation(args.generation_id + offset, args.seed + offset, remaining)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
