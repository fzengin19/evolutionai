"""Typed feature / metric availability registry (Phase B, roadmap section 3).

A bare ``feature_registry_id`` string is not enough: the predictor must know, per
field, WHICH family it belongs to, the EARLIEST stage it may legally be read at,
whether it is a stored-only raw series or a predictor-eligible scalar summary, and
whether it is an identity/selection field the model must never see. This registry
is that typed catalog.

Two hard rules the registry enforces (tested):
  * raw per-step series are ``storage_only`` and predictor-INELIGIBLE -- they are
    kept for offline loss-only / telemetry-only rebuilds, never flattened
    index-by-index into the predictor matrix;
  * identity + selection fields (candidate id, hashes, seeds, audit / confirmatory
    membership, predicted rank, selection reason) are predictor-INELIGIBLE -- they
    exist for bias/audit analysis, not for the model to memorize the outcome.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import campaign_schema as CS

FEATURE_REGISTRY_ID = "growth_predictor_features_4"
DERIVATION_VERSION = "phase_b_1"

FAMILIES = (
    "genome", "nuisance", "loss", "gradient", "optimizer", "gate", "cost",
    "retention", "selection",
)
ORIGINS = ("measured", "derived", "metadata", "unavailable")
DIRECTIONS = ("higher_is_better", "lower_is_better", "none")


@dataclass(frozen=True)
class FeatureRecord:
    name: str
    family: str
    earliest_available_stage: CS.ObservationStage
    origin: str
    predictor_eligible: bool
    storage_only: bool
    units: str | None
    direction: str
    nullable: bool
    derivation_version: str

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family!r}")
        if self.origin not in ORIGINS:
            raise ValueError(f"unknown origin {self.origin!r}")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"unknown direction {self.direction!r}")
        # A predictor-eligible field can never be a stored-only raw series.
        if self.predictor_eligible and self.storage_only:
            raise ValueError(f"{self.name}: predictor_eligible + storage_only")


_S = CS.ObservationStage


def _rec(name, family, stage, origin, *, eligible, storage_only=False, units=None,
         direction="none", nullable=True) -> FeatureRecord:
    return FeatureRecord(
        name=name, family=family, earliest_available_stage=stage, origin=origin,
        predictor_eligible=eligible, storage_only=storage_only, units=units,
        direction=direction, nullable=nullable, derivation_version=DERIVATION_VERSION)


FEATURE_RECORDS: tuple[FeatureRecord, ...] = (
    # -- genome (available at proposal) -------------------------------------------
    _rec("candidate_genome.depth", "genome", _S.PROPOSAL, "metadata", eligible=True,
         units="layers"),
    _rec("candidate_genome.lego_param_frac", "genome", _S.PROPOSAL, "metadata",
         eligible=True, direction="none"),
    _rec("candidate_genome.trainable_param_count", "genome", _S.PROPOSAL, "metadata",
         eligible=True, units="params"),
    _rec("candidate_genome.gate_type", "genome", _S.PROPOSAL, "metadata", eligible=True),
    _rec("candidate_genome.architecture_hash", "genome", _S.PROPOSAL, "metadata",
         eligible=False),          # identity -> ineligible
    _rec("candidate_genome.generator_seed", "genome", _S.PROPOSAL, "metadata",
         eligible=False),          # seed identity -> ineligible
    _rec("candidate_genome.generator_rule_id", "genome", _S.PROPOSAL, "metadata",
         eligible=False),
    # -- nuisance / base context --------------------------------------------------
    _rec("base_context.scale", "nuisance", _S.PROPOSAL, "metadata", eligible=True),
    _rec("base_context.base_param_count", "nuisance", _S.PROPOSAL, "metadata",
         eligible=True, units="params"),
    _rec("base_context.base_tokens", "nuisance", _S.PROPOSAL, "metadata",
         eligible=True, units="tokens"),
    _rec("base_context.precision", "nuisance", _S.PROPOSAL, "metadata", eligible=True),
    _rec("base_context.base_snapshot_id", "nuisance", _S.PROPOSAL, "metadata",
         eligible=False),          # base identity -> ineligible
    _rec("base_context.base_ckpt_sha256", "nuisance", _S.PROPOSAL, "metadata",
         eligible=False),
    _rec("base_context.parent_snapshot_id", "nuisance", _S.PROPOSAL, "metadata",
         eligible=False),
    # -- loss trajectory: RAW series (storage-only) + derived scalars -------------
    _rec("probe.crn_base_loss_series", "loss", _S.AFTER_N50, "measured",
         eligible=False, storage_only=True, units="nats"),
    _rec("probe.crn_grown_loss_series", "loss", _S.AFTER_N50, "measured",
         eligible=False, storage_only=True, units="nats"),
    _rec("probe.crn_delta_series", "loss", _S.AFTER_N50, "measured",
         eligible=False, storage_only=True, units="nats"),
    _rec("features.loss_drop_vs_base_last", "loss", _S.AFTER_N50, "derived",
         eligible=True, direction="higher_is_better", units="nats"),
    _rec("features.loss_drop_vs_base_last_window", "loss", _S.AFTER_N50, "derived",
         eligible=True, direction="higher_is_better", units="nats"),
    _rec("features.max_loss_spike", "loss", _S.AFTER_N50, "derived",
         eligible=True, direction="lower_is_better", units="nats"),
    _rec("features.late_slope", "loss", _S.AFTER_N50, "derived",
         eligible=True, direction="lower_is_better"),
    _rec("features.early_slope", "loss", _S.AFTER_N50, "derived",
         eligible=True, direction="lower_is_better"),
    _rec("features.improvement_acceleration", "loss", _S.AFTER_N50, "derived",
         eligible=True, direction="higher_is_better"),
    # -- gradient: RAW series + derived summary -----------------------------------
    _rec("probe.island_grad_rms_series", "gradient", _S.AFTER_N50, "measured",
         eligible=False, storage_only=True),
    _rec("features.gradient_summary.median", "gradient", _S.AFTER_N50, "derived",
         eligible=True),
    _rec("features.gradient_summary.finite_ratio", "gradient", _S.AFTER_N50, "derived",
         eligible=True, direction="higher_is_better"),
    _rec("features.gradient_summary.log10_range", "gradient", _S.AFTER_N50, "derived",
         eligible=True),
    _rec("features.island_grad_alive_ratio", "gradient", _S.AFTER_N50, "derived",
         eligible=True, direction="higher_is_better"),
    # -- gradient, per-LAYER credit assignment (schema v6): RAW nested series
    #    (storage-only) + depth-invariant derived scalars ---------------------------
    _rec("probe.island_layer_grad_rms_series", "gradient", _S.AFTER_N50, "measured",
         eligible=False, storage_only=True),
    _rec("features.layer_grad_summary.n_layers", "gradient", _S.AFTER_N50, "derived",
         eligible=True, units="layers"),
    _rec("features.layer_grad_summary.zero_layer_count", "gradient", _S.AFTER_N50,
         "derived", eligible=True, direction="lower_is_better", units="layers"),
    _rec("features.layer_grad_summary.min_share", "gradient", _S.AFTER_N50,
         "derived", eligible=True),
    _rec("features.layer_grad_summary.max_share", "gradient", _S.AFTER_N50,
         "derived", eligible=True),
    _rec("features.layer_grad_summary.cv", "gradient", _S.AFTER_N50,
         "derived", eligible=True),
    # -- optimizer distance + LR: RAW series + derived summary --------------------
    _rec("probe.xz_rel_dist_series", "optimizer", _S.AFTER_N50, "measured",
         eligible=False, storage_only=True),
    _rec("probe.optimizer_lr_series", "optimizer", _S.AFTER_N50, "measured",
         eligible=False, storage_only=True, units="lr"),
    _rec("features.optimizer_distance_summary.median", "optimizer", _S.AFTER_N50,
         "derived", eligible=True),
    _rec("features.optimizer_distance_summary.slope", "optimizer", _S.AFTER_N50,
         "derived", eligible=True),
    # -- gate: RAW series + derived summary ---------------------------------------
    _rec("probe.gate_value_series", "gate", _S.AFTER_N50, "measured",
         eligible=False, storage_only=True),
    _rec("features.gate_summary.final", "gate", _S.AFTER_N50, "derived", eligible=True),
    _rec("features.gate_summary.absolute_change", "gate", _S.AFTER_N50, "derived",
         eligible=True),
    _rec("features.gate_summary.boundary_hit_fraction", "gate", _S.AFTER_N50,
         "derived", eligible=True),
    # -- cost ---------------------------------------------------------------------
    _rec("cost.step_time", "cost", _S.AFTER_N50, "measured", eligible=True,
         units="seconds", direction="lower_is_better"),
    _rec("cost.peak_reserved_memory_bytes", "cost", _S.AFTER_N50, "measured",
         eligible=True, units="bytes", direction="lower_is_better"),
    _rec("cost.optimizer_state_bytes", "cost", _S.AFTER_N50, "measured",
         eligible=True, units="bytes", direction="lower_is_better"),
    _rec("cost.peak_vram", "cost", _S.AFTER_N50, "measured", eligible=True,
         units="gigabytes", direction="lower_is_better"),
    # -- retention / anchor (probe-time, per horizon): LABELS, not features -------
    _rec("anchor_observation.base_losses", "retention", _S.AFTER_N50, "measured",
         eligible=False, storage_only=True, units="nats"),
    _rec("anchor_observation.candidate_losses", "retention", _S.AFTER_N50, "measured",
         eligible=False, storage_only=True, units="nats"),
    _rec("anchor_observation.mean_loss_delta", "retention", _S.AFTER_N50, "measured",
         eligible=False, units="nats", direction="lower_is_better"),   # target
    _rec("anchor_observation.worst_loss_delta", "retention", _S.AFTER_N50, "measured",
         eligible=False, units="nats", direction="lower_is_better"),   # target
    # -- selection (identity / audit): predictor-INELIGIBLE -----------------------
    _rec("selection_context.selection_reason", "selection", _S.PROPOSAL, "metadata",
         eligible=False),
    _rec("selection_context.decision_id", "selection", _S.PROPOSAL, "metadata",
         eligible=False),
    _rec("selection_context.predicted_rank", "selection", _S.PROPOSAL, "metadata",
         eligible=False),
    _rec("selection_context.confirmatory_cohort_member", "selection", _S.PROPOSAL,
         "metadata", eligible=False),
    _rec("selection_context.excluded_from_fit", "selection", _S.PROPOSAL, "metadata",
         eligible=False),
    _rec("selection_context.selection_probability", "selection", _S.PROPOSAL,
         "metadata", eligible=False),
)

def _recs(family, stage, origin, names, *, direction="none", units=None) -> tuple:
    return tuple(_rec(n, family, stage, origin, eligible=True, direction=direction,
                      units=units) for n in names)


# The registry is an ALLOWLIST: to keep the predictor matrix well-defined it names
# EVERY currently-eligible flattened LEAF field explicitly -- NO wildcard container
# prefixes -- so a new, unregistered scalar (even one added under a registered
# summary/dict) defaults to DENIED instead of silently leaking in. The only
# non-exact admission is a narrow index pattern for the two genuine list fields
# (see _ELIGIBLE_LIST_PREFIXES). Identity / seed / selection fields are not listed
# here (and are additionally caught by the ineligible-substring guard).
FEATURE_RECORDS = FEATURE_RECORDS + (
    # loss trajectory scalars (derived, after_n20)
    *_recs("loss", _S.AFTER_N50, "derived", (
        "features.base_loss", "features.attached_loss", "features.attached_loss_source",
        "features.initial_loss_jump", "features.initial_loss_jump_pct",
        "features.max_loss_spike_pct", "features.loss_drop_from_attached",
        "features.time_to_recover_attached", "features.loss_slope_acceleration",
        "features.gate_delta", "features.identity_pass", "features.dead_gradient",
        "features.loss_improvement_per_mparam", "features.loss_improvement_per_second",
        "features.loss_improvement_per_gb_vram", "features.loss_improvement_per_optimizer_mb",
        "features.late_slope_per_mparam", "features.improvement_acceleration_per_mparam")),
    _rec("features.island_grad_median", "gradient", _S.AFTER_N50, "derived", eligible=True),
    _rec("features.island_grad_last", "gradient", _S.AFTER_N50, "derived", eligible=True),
    # bounded derived-summary LEAVES (each scalar registered EXPLICITLY -- no wildcard
    # container prefix, so a new unregistered scalar under a summary is DENIED).
    *_recs("gradient", _S.AFTER_N50, "derived", (
        "features.gradient_summary.finite_ratio", "features.gradient_summary.median",
        "features.gradient_summary.last", "features.gradient_summary.min",
        "features.gradient_summary.max", "features.gradient_summary.early_slope",
        "features.gradient_summary.late_slope", "features.gradient_summary.log10_range")),
    *_recs("optimizer", _S.AFTER_N50, "derived", (
        "features.optimizer_distance_summary.finite_ratio",
        "features.optimizer_distance_summary.median",
        "features.optimizer_distance_summary.last",
        "features.optimizer_distance_summary.min", "features.optimizer_distance_summary.max",
        "features.optimizer_distance_summary.early_slope",
        "features.optimizer_distance_summary.late_slope")),
    *_recs("gate", _S.AFTER_N50, "derived", (
        "features.gate_summary.initial", "features.gate_summary.final",
        "features.gate_summary.absolute_change", "features.gate_summary.min",
        "features.gate_summary.max", "features.gate_summary.slope",
        "features.gate_summary.boundary_hit_fraction")),
    # cost scalars
    *_recs("cost", _S.AFTER_N50, "measured", (
        "cost.trainable_param_count", "cost.optimizer_state_origin",
        "cost.cost_budget_id", "cost.flops_per_token", "cost.tokens_to_target_improvement")),
    # deterministic reject flags (safety signals, after_n20)
    *_recs("loss", _S.AFTER_N50, "derived", (
        "broken.construct_fail", "broken.identity_fail", "broken.gate_delta_fail",
        "broken.diverge", "broken.dead_gradient", "broken.loss_spike")),
    # genome scalar (proposal); layers / hyper_ports are LISTS, admitted by a narrow
    # index pattern (see _ELIGIBLE_LIST_PREFIXES), never a wildcard.
    _rec("candidate_genome.mutation_family", "genome", _S.PROPOSAL, "metadata", eligible=True),
    # nuisance / base LEAVES (proposal). Dict containers are expanded to their exact
    # leaf keys; identity fields (base_snapshot_id, *_sha256, parent_snapshot_id,
    # generation_id, seed_provenance) are deliberately NOT listed -> denied by default.
    *_recs("nuisance", _S.PROPOSAL, "metadata", (
        "base_context.reference_scale", "base_context.scale_path_id",
        "base_context.validation_status", "base_context.base_step",
        "base_context.corpus_id", "base_context.tokenizer_id", "base_context.cost_budget_id",
        "base_context.resolved_arch.dim", "base_context.resolved_arch.n_layers",
        "base_context.resolved_arch.n_heads", "base_context.resolved_arch.head_dim",
        "base_context.resolved_arch.ffn_mult", "base_context.resolved_arch.factorized_emb_rank",
        "base_context.resolved_arch.seq_len",
        "base_context.optimizer.name", "base_context.optimizer.lr",
        "base_context.optimizer.warmup_steps", "base_context.optimizer.weight_decay",
        "base_context.batch_plan.micro_batch", "base_context.batch_plan.accum",
        "base_context.batch_plan.seq_len",
        "base_context.fixed_base_val_loss.value",
        "base_context.fixed_base_val_loss.availability",
        "base_context.fixed_base_val_loss.reason",
        "base_context.recent_train_loss_slope.value",
        "base_context.recent_train_loss_slope.availability",
        "base_context.recent_train_loss_slope.reason",
        "base_context.recent_validation_loss_slope.value",
        "base_context.recent_validation_loss_slope.availability",
        "base_context.recent_validation_loss_slope.reason",
        "base_context.saturation_summary.value",
        "base_context.saturation_summary.availability",
        "base_context.saturation_summary.reason")),
)

FEATURE_BY_NAME: dict[str, FeatureRecord] = {r.name: r for r in FEATURE_RECORDS}
# Precomputed eligible names, the operational allowlist for the flattened matrix.
_ELIGIBLE_PREDICTOR_NAMES: tuple[str, ...] = tuple(
    r.name for r in FEATURE_RECORDS if r.predictor_eligible)


# Flattened-key substrings that mark an identity / selection / seed field the
# predictor must never consume, regardless of its horizon prefix (task 5). Used
# to gate the flattened predictor matrix that ``predictor_dataset`` builds.
_INELIGIBLE_SUBSTRINGS = (
    "seed", "hash", "sha256", "snapshot_id", "candidate_id", "generation_id",
    "generator_rule_id", "decision_id", "predicted_rank", "prediction_uncertainty",
    "selection_reason", "selection_probability", "probability_origin",
    "confirmatory", "excluded_from_fit", "audit", "bundle_id", "selection_policy",
)


def predictor_eligible_key(flat_key: str) -> bool:
    """The ineligible-substring guard: False for identity / seed / selection fields
    (matched by substring so a horizon prefix like ``n50__`` never smuggles one in).
    This is the DENY half; ``allowed_flat_key`` is the authoritative allowlist."""
    k = flat_key.lower()
    return not any(sub in k for sub in _INELIGIBLE_SUBSTRINGS)


def _normalize_flat_key(flat_key: str) -> str:
    """Map a flattened matrix key to its dotted registry name: strip the ``n<h>__``
    horizon prefix and the group prefix, then dots for the remaining ``__``.
    ``n50__features__late_slope`` -> ``features.late_slope``;
    ``genome__depth`` -> ``candidate_genome.depth``; ``base__scale`` -> ``base_context.scale``."""
    k = flat_key
    if k[:1] == "n":
        head, sep, rest = k.partition("__")
        if sep and head[1:].isdigit():
            k = rest
    for pre, dotted in (("genome__", "candidate_genome."), ("base__", "base_context."),
                        ("features__", "features."), ("cost__", "cost."),
                        ("broken__", "broken.")):
        if k.startswith(pre):
            k = dotted + k[len(pre):]
            break
    return k.replace("__", ".")


# The only two genuine LIST fields in the matrix. They are admitted by a NARROW
# index pattern (one index level + an enumerated subfield), never a wildcard, so a
# new scalar cannot ride in under them either.
_ELIGIBLE_LIST_PREFIXES = ("candidate_genome.layers", "candidate_genome.hyper_ports")
_LAYER_SUBFIELDS = frozenset({
    "position", "attention", "ffn", "norm", "cross", "ffn_hidden_mult"})
_ELIGIBLE_LEAF_NAMES = frozenset(_ELIGIBLE_PREDICTOR_NAMES)


def _matches_list_pattern(name: str) -> bool:
    """A narrow index pattern for the two list fields: ``candidate_genome.hyper_ports.<int>``
    and ``candidate_genome.layers.<int>.<enumerated subfield>``. Anything deeper or an
    unenumerated subfield is denied."""
    if name.startswith("candidate_genome.hyper_ports."):
        return name[len("candidate_genome.hyper_ports."):].isdigit()
    if name.startswith("candidate_genome.layers."):
        parts = name[len("candidate_genome.layers."):].split(".")
        return len(parts) == 2 and parts[0].isdigit() and parts[1] in _LAYER_SUBFIELDS
    return False


def allowed_flat_key(flat_key: str) -> bool:
    """ALLOWLIST gate for the flattened predictor matrix (task P2): a key is admitted
    ONLY if the registry names its EXACT leaf (no wildcard container prefixes) or it
    matches the narrow list index pattern, AND it is not an identity/seed/selection
    field. A new, unregistered scalar -- even one added under a registered summary or
    dict container -- defaults to DENIED."""
    if not predictor_eligible_key(flat_key):
        return False
    name = _normalize_flat_key(flat_key)
    return name in _ELIGIBLE_LEAF_NAMES or _matches_list_pattern(name)


def legal_at_stage(record: FeatureRecord, stage: CS.ObservationStage) -> bool:
    """A feature is legal in a stage matrix only if it is available at or before
    that stage -- the leakage rule the predictor stages depend on."""
    return int(record.earliest_available_stage) <= int(stage)


def predictor_eligible_names() -> list[str]:
    return [r.name for r in FEATURE_RECORDS if r.predictor_eligible]


def storage_only_names() -> list[str]:
    return [r.name for r in FEATURE_RECORDS if r.storage_only]


def feature_registry_dicts() -> list[dict[str, Any]]:
    records = []
    for r in FEATURE_RECORDS:
        rec = asdict(r)
        rec["earliest_available_stage"] = int(r.earliest_available_stage)
        records.append(rec)
    return records
