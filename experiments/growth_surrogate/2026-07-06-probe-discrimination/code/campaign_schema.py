"""Typed contracts for rich autonomous-growth campaign rows.

The raw JSONL remains append-only. New rows keep the historical fields and add
normalized blocks that make candidate-level joins and leakage-safe predictor
views deterministic. Legacy rows are intentionally not rewritten.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum, IntEnum
from typing import Any

# v6: per-LAYER island grad RMS series (credit assignment inside the lego) --
# probed rows must carry probe.island_layer_grad_rms_series, one entry per
# probe step. v5 introduced the hard_broken/quarantined severity split + the
# pre-registered ``recovery`` block + quarantine_rescue (council 2026-07-12).
DATASET_SCHEMA_VERSION = 7
# Historical rows written under an earlier schema. They are READ-ONLY: the
# offline analysis path adapts them in memory via ``adapt_legacy_row``; the
# durable files (including the immutable 455-row scale-10 dataset and the
# v5 Gen-0 scale-1 rows, which simply lack the layer series) are NEVER
# rewritten in place.
LEGACY_SCHEMA_VERSIONS: tuple[int, ...] = (3, 4, 5, 6)


class ObservationStage(IntEnum):
    # LADDER-2 (plan docs/plans/2026-07-13-ladder2-data-protocol.md): the N20
    # screen is retired (rank-uninformative; its dock signals are re-measured at
    # every horizon) and N200 is truncated to N125 (rank saturation, replay-
    # validated). N1000 is the stratified extreme-horizon anchor tier; N3000 is
    # a separate continuation stage for a frozen outcome-blind cohort.
    PROPOSAL = 0
    AFTER_N50 = 50
    AFTER_N125 = 125
    AFTER_N400 = 400
    AFTER_N1000 = 1_000
    AFTER_N3000 = 3_000
    POST_INTEGRATION = 10_000


class TargetKind(str, Enum):
    REGRESSION = "regression"
    BINARY = "binary"


class SelectionReason(str, Enum):
    """Typed reason a candidate was probed at a given horizon (task 7). The
    per-horizon reason replaces the historical constant ``coverage_bootstrap``
    label; ``OUTCOME_BLIND_AUDIT`` marks the seeded audit cohort whose
    membership is drawn BEFORE the deeper outcome is observed."""

    INITIAL_GENERATION = "initial_generation"
    SAFETY_PASS = "safety_pass"
    RANKED_PROMOTION = "ranked_promotion"
    OUTCOME_BLIND_AUDIT = "outcome_blind_audit"
    # Capped seeded-uniform draw from the QUARANTINED (soft-broken) pool: the
    # shock-then-recover cohort probed at deeper horizons for predictor
    # generality (council 2026-07-12). Inclusion probability is logged.
    QUARANTINE_RESCUE = "quarantine_rescue"
    # LADDER-2 (council 2026-07-13): guaranteed failure-tail labels -- the
    # BOTTOM of the composite ranking gets deep probes too, so the predictor
    # sees how bad candidates behave at depth, not only winners.
    BOTTOM_AUDIT = "bottom_audit"
    # LADDER-2 (council judge #4): an independent stream sampled uniformly at
    # generation BIRTH (before ANY outcome is observed), followed to N400
    # regardless of rank; quarantine closes it as ledgered attrition, never a
    # silent drop. Tests whether the selection rule suppresses classes.
    BIRTH_RANDOM_AUDIT = "birth_random_audit"
    CONTINUATION_COHORT = "continuation_cohort"


@dataclass(frozen=True)
class TargetSpec:
    name: str
    group: str
    kind: TargetKind
    earliest_feature_stage: ObservationStage
    label_stage: ObservationStage
    source_path: str
    horizon: int | None
    higher_is_better: bool


TARGET_SPECS: tuple[TargetSpec, ...] = (
    TargetSpec("quality_n50_loss_improvement", "quality", TargetKind.REGRESSION,
               ObservationStage.PROPOSAL, ObservationStage.AFTER_N50,
               "features.loss_drop_vs_base_last", 50, True),
    TargetSpec("quality_n125_loss_improvement", "quality", TargetKind.REGRESSION,
               ObservationStage.AFTER_N50, ObservationStage.AFTER_N125,
               "features.loss_drop_vs_base_last", 125, True),
    TargetSpec("quality_n400_loss_improvement", "quality", TargetKind.REGRESSION,
               ObservationStage.AFTER_N50, ObservationStage.AFTER_N400,
               "features.loss_drop_vs_base_last", 400, True),
    # Long-horizon confirmation label. N400 telemetry is the latest legal input
    # stage; N1000 remains an outcome and is never flattened into its own input
    # view. The final-window metric is used because it is the stable endpoint
    # recorded by the gate-dose confirmation protocol.
    TargetSpec("quality_n1000_loss_improvement", "quality", TargetKind.REGRESSION,
               ObservationStage.AFTER_N400, ObservationStage.AFTER_N1000,
               "features.loss_drop_vs_base_last_window", 1_000, True),
    TargetSpec("quality_n125_late_slope", "quality", TargetKind.REGRESSION,
               ObservationStage.AFTER_N50, ObservationStage.AFTER_N125,
               "features.late_slope", 125, False),
    TargetSpec("quality_n400_late_slope", "quality", TargetKind.REGRESSION,
               ObservationStage.AFTER_N125, ObservationStage.AFTER_N400,
               "features.late_slope", 400, False),
    TargetSpec("quality_long_horizon_validation_improvement", "quality",
               TargetKind.REGRESSION, ObservationStage.AFTER_N400,
               ObservationStage.POST_INTEGRATION,
               "post_integration_targets.validation_improvement", None, True),
    # Probe-time RETENTION on the deterministic fixed-anchor suite, measured at
    # each reached horizon (N50/N125/N400; N1000 rows also carry it, monitoring
    # only -- council 2026-07-13: anchors never gate decisions). Positive delta
    # == the grown candidate is WORSE than the frozen base on the anchor
    # batches, so higher_is_better is False. These are NOT post-integration
    # forgetting labels.
    TargetSpec("retention_n50_anchor_mean_loss_delta", "retention",
               TargetKind.REGRESSION, ObservationStage.PROPOSAL,
               ObservationStage.AFTER_N50,
               "anchor_observation.mean_loss_delta", 50, False),
    TargetSpec("retention_n50_anchor_worst_loss_delta", "retention",
               TargetKind.REGRESSION, ObservationStage.PROPOSAL,
               ObservationStage.AFTER_N50,
               "anchor_observation.worst_loss_delta", 50, False),
    TargetSpec("retention_n125_anchor_mean_loss_delta", "retention",
               TargetKind.REGRESSION, ObservationStage.AFTER_N50,
               ObservationStage.AFTER_N125,
               "anchor_observation.mean_loss_delta", 125, False),
    TargetSpec("retention_n125_anchor_worst_loss_delta", "retention",
               TargetKind.REGRESSION, ObservationStage.AFTER_N50,
               ObservationStage.AFTER_N125,
               "anchor_observation.worst_loss_delta", 125, False),
    TargetSpec("retention_n400_anchor_mean_loss_delta", "retention",
               TargetKind.REGRESSION, ObservationStage.AFTER_N125,
               ObservationStage.AFTER_N400,
               "anchor_observation.mean_loss_delta", 400, False),
    TargetSpec("retention_n400_anchor_worst_loss_delta", "retention",
               TargetKind.REGRESSION, ObservationStage.AFTER_N125,
               ObservationStage.AFTER_N400,
               "anchor_observation.worst_loss_delta", 400, False),
    TargetSpec("stability_n50_max_loss_spike", "stability", TargetKind.REGRESSION,
               ObservationStage.PROPOSAL, ObservationStage.AFTER_N50,
               "features.max_loss_spike", 50, False),
    TargetSpec("stability_n50_recovery_steps", "stability", TargetKind.REGRESSION,
               ObservationStage.PROPOSAL, ObservationStage.AFTER_N50,
               "features.time_to_recover_attached", 50, False),
    TargetSpec("stability_n50_dead_gradient", "stability", TargetKind.BINARY,
               ObservationStage.PROPOSAL, ObservationStage.AFTER_N50,
               "broken.dead_gradient", 50, False),
    TargetSpec("stability_n50_divergence", "stability", TargetKind.BINARY,
               ObservationStage.PROPOSAL, ObservationStage.AFTER_N50,
               "broken.diverge", 50, False),
    TargetSpec("cost_n50_step_time", "cost", TargetKind.REGRESSION,
               ObservationStage.PROPOSAL, ObservationStage.AFTER_N50,
               "cost.step_time", 50, False),
    TargetSpec("cost_n50_peak_reserved_memory", "cost", TargetKind.REGRESSION,
               ObservationStage.PROPOSAL, ObservationStage.AFTER_N50,
               "cost.peak_vram", 50, False),
    TargetSpec("cost_n50_optimizer_state_bytes", "cost", TargetKind.REGRESSION,
               ObservationStage.PROPOSAL, ObservationStage.AFTER_N50,
               "cost.optimizer_state_bytes", 50, False),
)

TARGET_BY_NAME: dict[str, TargetSpec] = {spec.name: spec for spec in TARGET_SPECS}

_REQUIRED_RICH_BLOCKS = (
    "candidate_genome",
    "base_context",
    "selection_context",
    "observation_context",
    "anchor_observation",
)
_SELECTION_REQUIRED = (
    "source",
    "selection_policy_id",
    "selection_reason",
    "selected_for_horizon",
    "candidate_pool_size",
    "eligible_pool_size",
    "source_quota",
    "audit_quota",
    "selection_probability",
    "probability_origin",
    "predictor_bundle_id",
    "predicted_rank",
    "prediction_uncertainty",
    "confirmatory_cohort_member",
    "excluded_from_fit",
    "decision_input_horizon",
    "decision_id",
)
# anchor_observation is present on EVERY row: measured at every LADDER-2
# horizon (N50/N125/N400/N1000). Monitoring only -- never a decision input.
ANCHOR_HORIZONS: tuple[int, ...] = (50, 125, 400, 1000)
# measured           -- the anchor suite ran and produced per-anchor losses;
# not_measured_diverged -- scheduled at N50+ but the candidate diverged (non-finite
#                       anchor loss), so retention scalars are null but the suite
#                       WAS attempted (plan fingerprint recorded);
# not_scheduled      -- N20 (never scheduled) or a dry run (no anchor infrastructure).
_ANCHOR_STATUS = ("measured", "not_measured_diverged", "not_scheduled")
_ANCHOR_REQUIRED = (
    "anchor_plan_id", "anchor_plan_version", "anchor_fingerprint",
    "base_checkpoint_sha256", "horizon", "status", "n_anchors",
    "base_losses", "candidate_losses", "loss_deltas", "mean_loss_delta",
    "worst_loss_delta", "improved_anchor_fraction", "measurement_origin",
    "evaluated_at_stage",
)


def not_scheduled_anchor_observation(horizon: int) -> dict[str, Any]:
    """The typed anchor block for a horizon where the suite is NOT run (N20). The
    block is always present so a row is self-describing; scalar fields are null."""
    return {
        "anchor_plan_id": None, "anchor_plan_version": None,
        "anchor_fingerprint": None, "base_checkpoint_sha256": None,
        "horizon": int(horizon), "status": "not_scheduled", "n_anchors": None,
        "base_losses": None, "candidate_losses": None, "loss_deltas": None,
        "mean_loss_delta": None, "worst_loss_delta": None,
        "improved_anchor_fraction": None, "measurement_origin": None,
        "evaluated_at_stage": None,
    }


def stage_for_n(n_steps: int) -> ObservationStage:
    n = int(n_steps)
    if n < 1:
        raise ValueError(f"probe horizon must be positive, got {n_steps}")
    if n <= 50:
        return ObservationStage.AFTER_N50
    if n <= 125:
        return ObservationStage.AFTER_N125
    if n <= 400:
        return ObservationStage.AFTER_N400
    if n <= 1_000:
        return ObservationStage.AFTER_N1000
    if n >= int(ObservationStage.POST_INTEGRATION):
        return ObservationStage.POST_INTEGRATION
    return ObservationStage.AFTER_N3000


def strata_counts(target_candidates: int) -> dict[int, dict[str, int]]:
    """LADDER-2 stratified deep-label quotas (council 2026-07-13), proportional
    to the pool. At the reference pool of 500: N125 = 120 top / 50 random /
    30 bottom, N400 = 20/10/10, N1000 = 1/1/1 (fixed extreme-horizon anchor)."""
    n = int(target_candidates)
    if n < 1:
        raise ValueError(f"target_candidates must be positive, got {target_candidates}")
    return {
        1: {"top": max(1, round(n * 0.24)), "random": max(1, round(n * 0.10)),
            "bottom": max(1, round(n * 0.06))},
        2: {"top": max(1, round(n * 0.04)), "random": max(1, round(n * 0.02)),
            "bottom": max(1, round(n * 0.02))},
        3: {"top": 1, "random": 1, "bottom": 1},
    }


# LADDER-2 birth-random audit: candidates drawn uniformly at generation BIRTH
# (before any outcome), followed to N400 regardless of rank (judge #4).
BIRTH_AUDIT_K = 8


def promotion_counts(target_candidates: int) -> dict[int, int | None]:
    """Per-tier TOTAL promotion budgets (sum of the strata). Tier 0 (the N50
    entry tier) probes every candidate."""
    strata = strata_counts(target_candidates)
    return {0: None, **{t: sum(s.values()) for t, s in strata.items()}}


def _candidate_genome(row: dict[str, Any]) -> dict[str, Any]:
    spec = row.get("lego_spec") or {}
    metadata = row.get("generator_metadata") or {}
    return {
        "architecture_hash": row.get("architecture_hash"),
        "mutation_family": "append_lego",
        "layers": list(spec.get("layers") or ()),
        "depth": metadata.get("depth", len(spec.get("layers") or ())),
        "hyper_ports": list(spec.get("hyper_ports") or ()),
        "gate_type": spec.get("gate_type"),
        "trainable_param_count": metadata.get("trainable_param_count"),
        "lego_param_frac": row.get("lego_param_frac"),
        "generator_seed": row.get("generator_seed"),
        "generator_rule_id": metadata.get("generator_version"),
    }


def _typed(value: Any, *, unavailable_reason: str,
           applicable: bool = True) -> dict[str, Any]:
    """A typed availability wrapper: an honest value + its provenance. A missing
    value is marked ``unavailable`` (or ``not_applicable_at_collection``) with a
    reason -- it is NEVER back-filled from a different field."""
    if not applicable:
        return {"value": None, "availability": "not_applicable_at_collection",
                "reason": unavailable_reason}
    if value is None:
        return {"value": None, "availability": "unavailable",
                "reason": unavailable_reason}
    return {"value": value, "availability": "measured", "reason": None}


def _seed_provenance(row: dict[str, Any]) -> dict[str, Any]:
    """DISTINCT seed fields (task 6). Collection-time seeds carry their real value
    or a typed unavailable marker; a missing seed is NEVER filled from the
    generator seed. Fold/permutation/bootstrap seeds are created downstream in
    Phase C/D, so they are ``not_applicable_at_collection`` here."""
    return {
        "generator_seed": _typed(
            row.get("generator_seed"), unavailable_reason="generator seed not on row"),
        "base_training_seed": _typed(
            row.get("base_training_seed"),
            unavailable_reason="base checkpoint did not record its training seed"),
        "corpus_shuffle_seed": _typed(
            row.get("corpus_shuffle_seed"),
            unavailable_reason="corpus shuffle seed not recorded at collection"),
        "probe_crn_seed": _typed(
            row.get("crn_seed"), unavailable_reason="probe CRN seed not on row"),
        "anchor_plan_seed": _typed(
            row.get("anchor_plan_seed"),
            unavailable_reason="anchor plan seed not on row"),
        "fold_assignment_seed": _typed(
            None, unavailable_reason="assigned in Phase C fold construction",
            applicable=False),
        "permutation_null_seed": _typed(
            None, unavailable_reason="drawn in Phase C/D null construction",
            applicable=False),
        "bootstrap_resample_seed": _typed(
            None, unavailable_reason="drawn in Phase D interval estimation",
            applicable=False),
    }


def _base_context(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "scale": row.get("scale"),
        "reference_scale": row.get("reference_scale"),
        "scale_path_id": row.get("scale_path_id"),
        "validation_status": row.get("validation_status"),
        "resolved_arch": dict(row.get("arch") or {}),
        "base_snapshot_id": row.get("base_snapshot_id"),
        "base_ckpt_sha256": row.get("base_ckpt_sha256"),
        "parent_snapshot_id": row.get("parent_snapshot_id"),
        "base_param_count": row.get("built_param_count"),
        "base_tokens": row.get("base_tokens"),
        "base_step": row.get("base_step"),
        "generation_id": row.get("generation_id"),
        "corpus_id": row.get("corpus_id"),
        "tokenizer_id": row.get("tokenizer_id", f"vocab{row.get('vocab_size')}"
                                if row.get("vocab_size") else None),
        "precision": row.get("precision"),
        "optimizer": dict(row.get("optimizer") or {}),
        "batch_plan": dict(row.get("batch_plan") or {}),
        "cost_budget_id": row.get("cost_budget_id"),
        "fixed_base_val_loss": _typed(
            row.get("fixed_base_val_loss"),
            unavailable_reason="base val loss not evaluated at collection"),
        "recent_train_loss_slope": _typed(
            row.get("recent_train_loss_slope"),
            unavailable_reason="train slope not in checkpoint metadata"),
        "recent_validation_loss_slope": _typed(
            row.get("recent_validation_loss_slope"),
            unavailable_reason="val slope not in checkpoint metadata"),
        "saturation_summary": _typed(
            row.get("saturation_summary"),
            unavailable_reason="saturation summary not in checkpoint metadata"),
        "seed_provenance": _seed_provenance(row),
    }


def _reason_value(reason: "SelectionReason | str | None") -> str:
    if reason is None:
        return SelectionReason.INITIAL_GENERATION.value
    if isinstance(reason, SelectionReason):
        return reason.value
    return SelectionReason(str(reason)).value


def enrich_row(
    row: dict[str, Any],
    *,
    selection_policy_id: str,
    candidate_pool_size: int,
    source_quota: int,
    selection_reason: "SelectionReason | str | None" = None,
    selected_for_horizon: int | None = None,
    eligible_pool_size: int | None = None,
    audit_quota: int = 0,
    selection_probability: float | None = None,
    probability_origin: str = "unavailable",
    predictor_bundle_id: str | None = None,
    predicted_rank: int | None = None,
    prediction_uncertainty: float | None = None,
    confirmatory_cohort_member: bool = False,
    excluded_from_fit: bool = False,
    decision_input_horizon: int | None = None,
    decision_id: str | None = None,
    anchor_observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a rich-schema copy while preserving every historical top-level field."""
    out = dict(row)
    out["dataset_schema_version"] = DATASET_SCHEMA_VERSION
    out["candidate_genome"] = _candidate_genome(out)
    out["base_context"] = _base_context(out)
    horizon = int(out["N"])
    sel_horizon = int(selected_for_horizon) if selected_for_horizon is not None else horizon
    if decision_id is None and out.get("candidate_id") is not None:
        decision_id = f"{out['candidate_id']}:h{sel_horizon}"
    out["selection_context"] = {
        "source": out.get("candidate_source"),
        "selection_policy_id": selection_policy_id,
        "selection_reason": _reason_value(selection_reason),
        "selected_for_horizon": sel_horizon,
        "candidate_pool_size": int(candidate_pool_size),
        "eligible_pool_size": int(eligible_pool_size)
        if eligible_pool_size is not None else int(candidate_pool_size),
        "source_quota": int(source_quota),
        "audit_quota": int(audit_quota),
        "selection_probability": selection_probability,
        "probability_origin": probability_origin,
        "predictor_bundle_id": predictor_bundle_id,
        "predicted_rank": predicted_rank,
        "prediction_uncertainty": prediction_uncertainty,
        "confirmatory_cohort_member": bool(confirmatory_cohort_member),
        "excluded_from_fit": bool(excluded_from_fit),
        "decision_input_horizon": decision_input_horizon,
        "decision_id": decision_id,
    }
    out["anchor_observation"] = (
        anchor_observation if anchor_observation is not None
        else not_scheduled_anchor_observation(horizon))
    out["observation_context"] = {
        "stage": stage_for_n(int(out["N"])).name.lower(),
        "stage_value": int(stage_for_n(int(out["N"]))),
        "probe_horizon": int(out["N"]),
        # Kept in lockstep with feature_registry.FEATURE_REGISTRY_ID (import
        # would be circular; accept_ladder2 asserts the equality mechanically).
        "feature_registry_id": "growth_predictor_features_4",
        "target_registry_id": "growth_predictor_targets_4",
    }
    return out


def validate_row(row: dict[str, Any]) -> tuple[bool, str]:
    if not isinstance(row, dict):
        return False, "row must be a dict"
    if row.get("dataset_schema_version") != DATASET_SCHEMA_VERSION:
        return False, f"dataset_schema_version must be {DATASET_SCHEMA_VERSION}"
    for key in _REQUIRED_RICH_BLOCKS:
        if not isinstance(row.get(key), dict):
            return False, f"{key} must be a dict"
    for key in _SELECTION_REQUIRED:
        if key not in row["selection_context"]:
            return False, f"selection_context.{key} is required"
    if not row["selection_context"].get("selection_policy_id"):
        return False, "selection_context.selection_policy_id must be non-empty"
    if int(row["selection_context"].get("candidate_pool_size", 0)) < 1:
        return False, "selection_context.candidate_pool_size must be positive"
    if int(row["selection_context"].get("source_quota", -1)) < 0:
        return False, "selection_context.source_quota must be non-negative"
    try:
        expected_stage = stage_for_n(int(row["N"]))
    except (KeyError, TypeError, ValueError) as exc:
        return False, f"invalid probe horizon: {exc}"
    if not isinstance(row["selection_context"].get("selection_reason"), str):
        return False, "selection_context.selection_reason must be a string"
    try:
        SelectionReason(row["selection_context"]["selection_reason"])
    except ValueError:
        return False, "selection_context.selection_reason is not a typed reason"
    if row["observation_context"].get("stage_value") != int(expected_stage):
        return False, "observation_context stage does not match N"
    # v5 severity split: both booleans present, mutually exclusive, and jointly
    # consistent with the historical any-flag objective_broken field.
    hard = row.get("hard_broken")
    quarantined = row.get("quarantined")
    if not isinstance(hard, bool) or not isinstance(quarantined, bool):
        return False, "hard_broken and quarantined must be booleans (schema v5)"
    if hard and quarantined:
        return False, "hard_broken and quarantined are mutually exclusive"
    if bool(row.get("objective_broken")) != (hard or quarantined):
        return False, "objective_broken must equal hard_broken OR quarantined"
    recovery = row.get("recovery")
    if not isinstance(recovery, dict) or "recovered" not in recovery \
            or not recovery.get("criterion_id"):
        return False, ("recovery block with criterion_id and recovered is "
                       "required (schema v5)")
    broken = row.get("broken")
    if not isinstance(broken, dict) or "loss_spike" not in broken:
        return False, "broken.loss_spike flag is required (schema v5)"
    # v6 layer-level credit assignment: every PROBED row (a probe block that
    # carries the CRN loss series) must also carry the per-layer grad series,
    # step-aligned. construct_fail rows have no series at all -> exempt.
    probe_blk = row.get("probe")
    if isinstance(probe_blk, dict) and "crn_grown_loss_series" in probe_blk:
        layer_series = probe_blk.get("island_layer_grad_rms_series")
        if not isinstance(layer_series, list):
            return False, ("probe.island_layer_grad_rms_series is required for "
                           "probed rows (schema v6)")
        if len(layer_series) != len(probe_blk.get("crn_grown_loss_series") or []):
            return False, ("probe.island_layer_grad_rms_series must be step-aligned "
                           "with crn_grown_loss_series (schema v6)")
    ok_anchor, why_anchor = _validate_anchor(
        row["anchor_observation"], int(row["N"]), dry_run=bool(row.get("dry_run")),
        diverge_flag=bool((row.get("broken") or {}).get("diverge")))
    if not ok_anchor:
        return False, why_anchor
    genome = row["candidate_genome"]
    if not genome.get("architecture_hash"):
        return False, "candidate_genome.architecture_hash must be non-empty"
    if not isinstance(genome.get("layers"), list) or not genome["layers"]:
        return False, "candidate_genome.layers must be a non-empty list"
    return True, ""


def _validate_anchor(anchor: dict[str, Any], horizon: int, *,
                     dry_run: bool = False,
                     diverge_flag: bool = False) -> tuple[bool, str]:
    for key in _ANCHOR_REQUIRED:
        if key not in anchor:
            return False, f"anchor_observation.{key} is required"
    status = anchor.get("status")
    if status not in _ANCHOR_STATUS:
        return False, f"anchor_observation.status not in {_ANCHOR_STATUS}"
    scheduled = horizon in ANCHOR_HORIZONS
    if not scheduled and status != "not_scheduled":
        return False, f"anchor suite must be not_scheduled at N={horizon}"
    if scheduled and status == "not_scheduled" and not dry_run:
        # A REAL collection must never silently skip retention at a scheduled
        # horizon: it is either measured or explicitly not_measured_diverged.
        return False, (f"real collection must measure or mark diverged the anchor "
                       f"suite at scheduled N={horizon}, not leave it not_scheduled")
    if status == "not_measured_diverged" and not diverge_flag:
        # A not-measured-diverged anchor block is only consistent when the candidate
        # is ALSO flagged diverge -- otherwise a clean candidate (e.g. an OOM that
        # was wrongly nulled) would be mislabeled diverged.
        return False, ("anchor_observation not_measured_diverged requires "
                       "broken.diverge=True")
    if status == "measured":
        for key in ("base_losses", "candidate_losses", "loss_deltas"):
            if not isinstance(anchor.get(key), list) or not anchor[key]:
                return False, f"anchor_observation.{key} must be a non-empty list"
        n = anchor.get("n_anchors")
        if not (isinstance(n, int) and n == len(anchor["loss_deltas"])):
            return False, "anchor_observation.n_anchors must match loss_deltas length"
        for key in ("mean_loss_delta", "worst_loss_delta", "improved_anchor_fraction"):
            if not isinstance(anchor.get(key), (int, float)):
                return False, f"anchor_observation.{key} must be numeric when measured"
        if not anchor.get("anchor_fingerprint"):
            return False, "anchor_observation.anchor_fingerprint required when measured"
    return True, ""


def adapt_legacy_row(row: dict[str, Any]) -> dict[str, Any]:
    """READ-ONLY view of a historical (pre-current-schema) row for offline
    analysis. Returns a COPY tagged with its origin; the input object and any
    durable file are never mutated. Rows already at the current version pass
    through unchanged. Unknown/legacy versions are accepted for reading only --
    they are never re-validated as current or written back."""
    version = row.get("dataset_schema_version")
    adapted = dict(row)
    if version == DATASET_SCHEMA_VERSION:
        return adapted
    # None == an unversioned historical row (e.g. the immutable 455-row dataset,
    # written before schema versioning); a listed legacy version is also readable.
    # Any OTHER positive version is unknown and refused (read-only, never rewritten).
    if version is None or version in LEGACY_SCHEMA_VERSIONS:
        adapted["_legacy_schema_version"] = version
        adapted["_legacy_adapted_read_only"] = True
        return adapted
    raise ValueError(
        f"row schema {version!r} is neither current ({DATASET_SCHEMA_VERSION}) "
        f"nor a known legacy version {LEGACY_SCHEMA_VERSIONS} / unversioned")


def target_registry_dicts() -> list[dict[str, Any]]:
    records = []
    for spec in TARGET_SPECS:
        record = asdict(spec)
        record["kind"] = spec.kind.value
        record["earliest_feature_stage"] = int(spec.earliest_feature_stage)
        record["label_stage"] = int(spec.label_stage)
        records.append(record)
    return records
