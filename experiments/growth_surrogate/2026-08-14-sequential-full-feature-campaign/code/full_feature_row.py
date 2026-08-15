"""Full-feature (136-field) candidate row builder for the sequential arm C campaign.

Experiment-lane, PURE-ish module: imports ``feature_registry`` / ``metrics`` from
the sibling ``2026-07-06-probe-discrimination/code`` folder verbatim, the SAME
cross-experiment reuse pattern ``tournament_recipe.py`` already uses for
``random_legos``. The module has NO side effects and NO ``evolutionai`` import,
so it can be unit-tested in the torch-free sandbox.

Public contract:
    ``build_full_feature_row(*, tel, broken, candidate_ctx, run_ctx)``
    returns a ``dict`` whose key set is EXACTLY
    ``feature_registry.FEATURE_BY_NAME.keys()`` (136 unique names, read live --
    not hardcoded -- so a future registry change can never silently desync the
    logger from its own source of truth). Missing data lands as ``None``; the
    row is never partial because a field is absent.

Assembly sources (see ``feature_registry`` for the per-field contract):
    * ``loss`` family (33)        <- ``metrics.all_features(tel, broken=broken)``
                                    flat leaf extraction
    * ``gradient`` family (21)    <- same; nested under ``features.gradient_summary``
                                    and ``features.layer_grad_summary``
    * ``optimizer`` family (11)   <- same; under ``features.optimizer_distance_summary``
    * ``gate`` family (11)        <- same; under ``features.gate_summary``
    * ``genome`` family (8)       <- ``candidate_ctx`` (LegoSpec + generator metadata)
    * ``cost`` family (9)         <- ``candidate_ctx`` cost + ``run_ctx`` budget
    * ``nuisance`` / ``base_context.*`` (40) <- ``run_ctx`` (event-level provenance,
                                    same for every candidate in one event)
    * ``selection`` family (6)    <- explicit ``None`` for every field this
                                    campaign (predictor-training bookkeeping is
                                    Phase-3-gated per the project's standing rule)
    * ``retention`` family (4)    <- from arm C's existing regression/rollback
                                    mechanism (per SPEC: ``None`` if no check
                                    has run yet for this event)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Cross-experiment import: the surrogate ``code`` folder is NOT a Python
# package (hyphen in the dir name); add it to ``sys.path`` once at import.
# Path layout (this file is under
# experiments/growth_surrogate/<this-experiment>/code/, so ``parents[2]``
# is already ``experiments/growth_surrogate`` -- go directly to the sibling
# experiment folder).
_SURROGATE_CODE = (
    Path(__file__).resolve().parents[2]
    / "2026-07-06-probe-discrimination"
    / "code"
)
if str(_SURROGATE_CODE) not in sys.path:
    sys.path.insert(0, str(_SURROGATE_CODE))

import feature_registry as fr  # noqa: E402
import metrics as M  # noqa: E402


CAMPAIGN_ROW_KIND = "full_features"
CAMPAIGN_BUILDER_ID = "full_feature_row_1"
SELECTION_NULL_REASON = "phase_3_gated_no_train_holdout_split"


# --------------------------------------------------------------------------
# Field -> extraction strategy. The strategy is a function that takes the
# three inputs (``tel`` / ``candidate_ctx`` / ``run_ctx``) and returns the
# field's value (or ``None``). This is the ONLY map; no field is special-cased
# outside this table, so a future field addition needs exactly ONE line here.
# --------------------------------------------------------------------------

# Loss family: ``features.*`` and ``broken.*`` + nested ``features.gate_summary``
# / ``features.gradient_summary`` / ``features.optimizer_distance_summary`` /
# ``features.layer_grad_summary``. The nested summaries are flattened by
# ``_flatten_metrics`` below.
_LOSS_FIELDS = (
    "features.base_loss", "features.attached_loss", "features.attached_loss_source",
    "features.initial_loss_jump", "features.initial_loss_jump_pct",
    "features.max_loss_spike", "features.max_loss_spike_pct",
    "features.loss_drop_from_attached", "features.time_to_recover_attached",
    "features.loss_slope_acceleration", "features.gate_delta",
    "features.identity_pass",
    "features.loss_drop_vs_base_last", "features.loss_drop_vs_base_last_window",
    "features.late_slope", "features.early_slope",
    "features.improvement_acceleration",
    "features.loss_improvement_per_mparam", "features.loss_improvement_per_second",
    "features.loss_improvement_per_gb_vram", "features.loss_improvement_per_optimizer_mb",
    "features.late_slope_per_mparam", "features.improvement_acceleration_per_mparam",
    # The 6 ``broken.*`` flags are populated DIRECTLY from the ``broken``
    # argument (``tournament_recipe.py``'s ``verdict["flags"]`` dict, which
    # ``_health()`` already computes via ``objective_broken()`` per
    # candidate -- F1-fix). They bypass ``metrics.all_features()``'s
    # own dropped-on-the-floor rendering (the metrics pipeline emits only
    # ``broken.dead_gradient`` via ``trajectory_features``; the other 5
    # never appear in ``all_features()``'s output at all).
    "broken.construct_fail", "broken.identity_fail", "broken.gate_delta_fail",
    "broken.diverge", "broken.dead_gradient", "broken.loss_spike",
    # These 3 sit in the ``gradient`` family in the registry but the metrics
    # module produces them on ``trajectory_features`` -- they live in the
    # same flat dict, so no special case is needed.
    "features.island_grad_median", "features.island_grad_last",
    "features.island_grad_alive_ratio",
)

_GRADIENT_SUMMARY_FIELDS = (
    "features.gradient_summary.median", "features.gradient_summary.finite_ratio",
    "features.gradient_summary.log10_range", "features.gradient_summary.last",
    "features.gradient_summary.min", "features.gradient_summary.max",
    "features.gradient_summary.early_slope", "features.gradient_summary.late_slope",
)
_OPTIMIZER_SUMMARY_FIELDS = (
    "features.optimizer_distance_summary.median",
    "features.optimizer_distance_summary.finite_ratio",
    "features.optimizer_distance_summary.last",
    "features.optimizer_distance_summary.min",
    "features.optimizer_distance_summary.max",
    "features.optimizer_distance_summary.early_slope",
    "features.optimizer_distance_summary.late_slope",
    "features.optimizer_distance_summary.slope",
)
_GATE_SUMMARY_FIELDS = (
    "features.gate_summary.initial", "features.gate_summary.final",
    "features.gate_summary.absolute_change", "features.gate_summary.min",
    "features.gate_summary.max", "features.gate_summary.slope",
    "features.gate_summary.boundary_hit_fraction",
)
_LAYER_GRAD_SUMMARY_FIELDS = (
    "features.layer_grad_summary.n_layers",
    "features.layer_grad_summary.zero_layer_count",
    "features.layer_grad_summary.min_share", "features.layer_grad_summary.max_share",
    "features.layer_grad_summary.cv",
)


def _flatten_metrics(all_feats: dict) -> dict[str, Any]:
    """Flatten ``metrics.all_features``'s nested ``gradient_summary`` /
    ``layer_grad_summary`` / ``optimizer_distance_summary`` / ``gate_summary``
    dicts into the registry's dotted flat-key form (``features.<family>.<leaf>``).
    The top-level scalar fields are PREFIXED with ``features.`` because that
    is the registry's canonical dotted name (``loss_drop_vs_base_last`` ->
    ``features.loss_drop_vs_base_last``); the prefix-free keys would silently
    miss the coverage test even though the data is there. Non-finite floats
    are normalised to ``None`` so the JSONL contract holds.

    NOTE: ``dead_gradient`` is no longer special-cased here -- the caller
    populates BOTH ``features.dead_gradient`` AND ``broken.dead_gradient``
    from the same source (``broken`` argument, F2-fix) so the two
    structurally-identical registry entries carry the identical value.
    """
    out: dict[str, Any] = {}
    for name, value in all_feats.items():
        # Four nested sub-dicts: the registry's dotted form has the ``features.``
        # prefix the metrics module drops.
        if name in ("gradient_summary", "layer_grad_summary",
                    "optimizer_distance_summary", "gate_summary"):
            for leaf, leaf_value in (value or {}).items():
                flat_key = f"features.{name}.{leaf}"
                out[flat_key] = _coerce_value(leaf_value)
        else:
            # All other top-level keys (including ``dead_gradient``) are
            # scalar: prefix with ``features.`` so the row matches the
            # registry's canonical name.
            out[f"features.{name}"] = _coerce_value(value)
    return out


def _coerce_value(value: Any) -> Any:
    """Normalise to JSON-safe: None passes; bool passes; ints/floats pass
    (NaN/Inf -> None so the JSONL writer does not emit ``allow_nan=True``
    literals); everything else is passed through (str, list, dict)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        import math
        return value if math.isfinite(value) else None
    return value


# --------------------------------------------------------------------------
# Per-family extractors. Each returns the FULL set of leaf values for its
# family, keyed by dotted registry name.
# --------------------------------------------------------------------------


def _extract_loss_gradient_optimizer_gate(
    tel: dict, broken: dict | None
) -> dict[str, Any]:
    """The four families that ``metrics.all_features`` already derives from
    raw tel. ``broken`` is the SAME dict ``tournament_recipe.py``'s
    ``_health()`` computes per candidate (``objective_broken()``'s ``flags``
    dict, the deterministic reject summary -- F1-fix)."""
    derived = M.all_features(tel, broken=broken)
    flat = _flatten_metrics(derived)
    out: dict[str, Any] = {}
    for fname in _LOSS_FIELDS:
        out[fname] = flat.get(fname)
    for fname in _GRADIENT_SUMMARY_FIELDS:
        out[fname] = flat.get(fname)
    for fname in _OPTIMIZER_SUMMARY_FIELDS:
        out[fname] = flat.get(fname)
    for fname in _GATE_SUMMARY_FIELDS:
        out[fname] = flat.get(fname)
    for fname in _LAYER_GRAD_SUMMARY_FIELDS:
        out[fname] = flat.get(fname)
    # F1 + F2: source the 6 ``broken.*`` flags + ``features.dead_gradient``
    # DIRECTLY from the ``broken`` argument. ``metrics.all_features()`` only
    # surfaces ONE of these (``dead_gradient``, via ``trajectory_features``,
    # which itself just reads ``broken.get('dead_gradient')``); the OTHER
    # 5 never appear in ``all_features()``'s output at all -- they would be
    # left as ``None`` even when ``broken`` is the real, fully-populated
    # flags dict. Threading through unchanged here, with the explicit
    # ``isinstance(broken, dict)`` guard, is the deterministic fix.
    broken_dg: bool | None = (
        broken.get("dead_gradient") if isinstance(broken, dict) else None
    )
    for key in (
        "construct_fail", "identity_fail", "gate_delta_fail",
        "diverge", "dead_gradient", "loss_spike",
    ):
        out[f"broken.{key}"] = _coerce_value(
            broken.get(key) if isinstance(broken, dict) else None
        )
    # F2: ``features.dead_gradient`` and ``broken.dead_gradient`` are
    # declared via the SAME ``_recs(...)`` bulk helper with the SAME
    # family/stage/origin/eligibility default -- structurally-identical
    # registry entries under two different key namespaces. Deterministic
    # rule: they carry the SAME value. Emit the identical boolean at
    # both names (no semantic guess -- the registry's own metadata is
    # the source of truth).
    out["features.dead_gradient"] = _coerce_value(broken_dg)
    # Storage-only RAW series from ``probe.*`` (the predictor-INELIGIBLE source
    # of truth -- they are emitted as-is so a downstream rebuild can re-derive
    # the derived fields without re-running the probe). Each maps directly to
    # the corresponding tel field; missing -> None.
    out["probe.crn_base_loss_series"] = list(tel.get("crn_base_loss_series") or [])
    out["probe.crn_grown_loss_series"] = list(tel.get("crn_grown_loss_series") or [])
    out["probe.crn_delta_series"] = list(tel.get("crn_delta_series") or [])
    out["probe.island_grad_rms_series"] = list(tel.get("island_grad_rms_series") or [])
    out["probe.island_layer_grad_rms_series"] = list(
        tel.get("island_layer_grad_rms_series") or []
    )
    out["probe.xz_rel_dist_series"] = list(tel.get("xz_rel_dist_series") or [])
    out["probe.optimizer_lr_series"] = list(tel.get("optimizer_lr_series") or [])
    out["probe.gate_value_series"] = list(tel.get("gate_value_series") or [])
    return out


def _extract_genome(candidate_ctx: dict, run_ctx: dict | None) -> dict[str, Any]:
    """Per-candidate genome fields. ``candidate_ctx`` must carry:

      * ``spec``              -- the ``LegoSpec`` (or a duck-typed object
                                 exposing ``name`` / ``layers`` / ``hyper_ports``
                                 / ``gate_type``);
      * ``metadata``          -- the per-candidate metadata dict produced by
                                 ``random_legos.generate()``'s ``_metadata``
                                 helper (``trainable_param_count``, ``depth``,
                                 ``attention_sequence``, ...).

      ``run_ctx`` is required for ``lego_param_frac``: the SPEC's SS2a table
      specifies the fraction as
      ``candidate.meta["trainable_param_count"] / run_ctx["base_context"]
      ["base_param_count"]`` -- the SAME value the row's own
      ``base_context.base_param_count`` field carries. NOT re-derived from
      ``base_spec.dim`` or any other live object (F7-fix: a fraction over
      1.0 is definitionally wrong for a candidate's ``<< base`` scale;
      a 200x value means the denominator is ``base_spec.dim``, the hidden
      dimension, NOT a parameter count).
    """
    spec = candidate_ctx.get("spec")
    meta = candidate_ctx.get("metadata") or {}
    spec_layers = getattr(spec, "layers", ()) if spec is not None else ()
    spec_hyper_ports = getattr(spec, "hyper_ports", ()) if spec is not None else ()
    spec_gate_type = getattr(spec, "gate_type", None) if spec is not None else None

    n_layers = meta.get("depth", len(spec_layers))
    n_hyper_ports = len(spec_hyper_ports) if spec_hyper_ports else len(
        meta.get("hyper_ports", ())
    )
    trainable = meta.get("trainable_param_count")
    # F7: ``lego_param_frac`` = trainable / base_param_count, both positive.
    # The denominator is read from the SAME already-built ``run_ctx`` the row's
    # own ``base_context.base_param_count`` carries -- NOT re-derived from
    # ``base_spec.dim`` (the hidden dimension, NOT a param count) or any
    # other live object. ``None`` when either side is missing -- never a
    # fabricated default.
    base_param_count: int | None = None
    if isinstance(run_ctx, dict):
        bc = run_ctx.get("base_context") or {}
        v = bc.get("base_param_count")
        if isinstance(v, (int, float)) and float(v) > 0:
            base_param_count = int(v)
    if trainable is not None and base_param_count is not None and base_param_count > 0:
        lego_param_frac: float | None = float(trainable) / float(base_param_count)
    else:
        lego_param_frac = None
    out: dict[str, Any] = {
        "candidate_genome.depth": int(n_layers or 0),
        "candidate_genome.lego_param_frac": lego_param_frac,
        "candidate_genome.trainable_param_count": (
            int(trainable) if trainable is not None else None
        ),
        "candidate_genome.gate_type": (
            str(spec_gate_type) if spec_gate_type is not None else None
        ),
        "candidate_genome.architecture_hash": meta.get("architecture_hash"),
        "candidate_genome.generator_seed": meta.get("generator_seed"),
        "candidate_genome.generator_rule_id": meta.get(
            "generator_rule_id", meta.get("generator_version")
        ),
        # The 8th genome field: ``mutation_family``. ``random_legos`` does
        # not currently tag candidates with this; the registry documents it
        # as a metadata field, so we leave it None when absent rather than
        # fabricating one.
        "candidate_genome.mutation_family": None,
    }
    # List-pattern fields (the two genuine list fields the registry admits):
    # ``candidate_genome.layers.<int>.<position|attention|ffn|norm|cross|ffn_hidden_mult>``
    # and ``candidate_genome.hyper_ports.<int>``. These are NOT in the
    # ``FEATURE_BY_NAME`` dict (they're admitted by ``_matches_list_pattern``
    # only), so ``build_full_feature_row`` does not need to emit them -- the
    # 8 LEAF genome fields above are the exact registry contract.
    return out


def _extract_cost(candidate_ctx: dict, run_ctx: dict) -> dict[str, Any]:
    """Per-candidate cost fields. ``candidate_ctx.cost`` may carry:

      * ``step_time``              -- seconds for the candidate's probe rung;
      * ``peak_reserved_memory_bytes`` -- CUDA reserved peak;
      * ``optimizer_state_bytes``  -- new-params optim-state bytes;
      * ``peak_vram``              -- gigabytes convenience.

    The cost-scalar fields (``trainable_param_count``, ``optimizer_state_origin``,
    ``cost_budget_id``, ``flops_per_token``, ``tokens_to_target_improvement``)
    are project-wide; they come from ``candidate_ctx`` (the same source the
    existing ``metrics._cost_normalized`` reads) and fall back to ``run_ctx``.
    """
    cost = candidate_ctx.get("cost") or {}
    if not cost:
        cost = (candidate_ctx.get("tel") or {}).get("cost") or {}
    run_cost = run_ctx.get("cost") or {}
    trainable = (
        candidate_ctx.get("metadata", {}).get("trainable_param_count")
        if candidate_ctx.get("metadata") else None
    )
    return {
        "cost.step_time": _coerce_value(cost.get("step_time")),
        "cost.peak_reserved_memory_bytes": _coerce_value(
            cost.get("peak_reserved_memory_bytes")
        ),
        "cost.optimizer_state_bytes": _coerce_value(
            cost.get("optimizer_state_bytes")
        ),
        "cost.peak_vram": _coerce_value(cost.get("peak_vram")),
        "cost.trainable_param_count": (
            int(trainable) if trainable is not None else None
        ),
        "cost.optimizer_state_origin": cost.get(
            "optimizer_state_origin", run_cost.get("optimizer_state_origin")
        ),
        "cost.cost_budget_id": (
            cost.get("cost_budget_id")
            or run_cost.get("cost_budget_id")
            or run_ctx.get("cost_budget_id")
        ),
        "cost.flops_per_token": _coerce_value(
            cost.get("flops_per_token", run_cost.get("flops_per_token"))
        ),
        "cost.tokens_to_target_improvement": _coerce_value(
            cost.get("tokens_to_target_improvement",
                     run_cost.get("tokens_to_target_improvement"))
        ),
    }


def _extract_nuisance(run_ctx: dict) -> dict[str, Any]:
    """Run-level nuisance / base_context fields -- SAME for every candidate
    in one event, but emitted per-candidate so downstream consumers can
    join rows without a separate event-sidecar lookup. ``run_ctx`` must
    expose ``base_context`` (a flat dict keyed by dotted registry name)
    and ``nuisance`` (a flat dict keyed by dotted registry name); the two
    families share the dotted prefix ``base_context.`` in the registry.

    Any registry field absent from ``run_ctx`` is emitted as ``None`` (the
    row is complete, not partial).
    """
    base = run_ctx.get("base_context") or {}
    nuisance = run_ctx.get("nuisance") or {}
    out: dict[str, Any] = {}
    # 7 ``nuisance`` / ``base_context.*`` dotted names per the registry's
    # canonical ordering. We DO NOT hardcode them -- iterate over the
    # registry's actual records so a future addition lands automatically.
    nuisance_names = [r.name for r in fr.FEATURE_RECORDS if r.family == "nuisance"]
    for name in nuisance_names:
        out[name] = _coerce_value(base.get(name, nuisance.get(name)))
    return out


def _extract_selection() -> dict[str, Any]:
    """Phase-3-gated per the project's standing rule. ALL 6 selection
    fields are explicit ``None`` with the same sentinel reason so a
    downstream consumer can tell apart "deliberately null because
    Phase-3 is gated" from "absent because of an upstream bug"."""
    out: dict[str, Any] = {}
    selection_names = [r.name for r in fr.FEATURE_RECORDS if r.family == "selection"]
    for name in selection_names:
        out[name] = None
    return out


def _extract_retention(candidate_ctx: dict, run_ctx: dict) -> dict[str, Any]:
    """Retention / anchor-observation. The SPEC's SS2d (revision 2 corrected
    from revision 1's wrong mapping) explicitly says: read the
    measured ``pre_val`` / ``post_val`` SCALAR pair from
    ``run_ctx.anchor_observation`` (sourced from the round log's segment
    boundary by the campaign driver, see F8-fix in
    ``run_full_feature_campaign.py``), map them into the schema as one-
    element lists, and report
    ``mean_loss_delta == worst_loss_delta == (post_val - pre_val)``.

    Revision 1 wrongly cited the CONFIG thresholds (``regression_margin`` /
    ``val_regression_eps``) -- those are the margins the regression check
    compares the measured pre/post pair against, NOT the retention
    family's data. Revision 2 corrected the mapping; F8-fix enforces it.

    ``None`` for every field before the round logger has recorded a 2nd
    segment (i.e. before the 2nd Lego commits -- no regression check has
    run yet, the documented case).
    """
    anchor = (run_ctx.get("anchor_observation") or {}) if isinstance(run_ctx, dict) else {}
    # F8: read the measured SCALAR pair, NOT the config thresholds. ``None``
    # for both pre_val and post_val (or either missing) -> all four fields
    # stay None (no fabricated / placeholder values).
    pre_val = anchor.get("pre_val")
    post_val = anchor.get("post_val")
    if isinstance(pre_val, (int, float)) and isinstance(post_val, (int, float)):
        pre_f = float(pre_val)
        post_f = float(post_val)
        # Map the single scalar pair into the schema as one-element lists.
        base_losses = [pre_f]
        candidate_losses = [post_f]
        # Both deltas equal because there is only one observation.
        delta = post_f - pre_f
        mean_loss_delta = delta
        worst_loss_delta = delta
    else:
        base_losses = []
        candidate_losses = []
        mean_loss_delta = None
        worst_loss_delta = None
    out: dict[str, Any] = {
        # Storage-only series: passed through verbatim (one-element lists,
        # the documented honest substitute -- arm C has no array-valued
        # anchor observation mechanism; the old harness's
        # ``base_losses`` / ``candidate_losses`` plurals are mapped to
        # one observation each). Missing -> empty list (not None, so the
        # JSONL ``allow_nan=False`` contract holds).
        "anchor_observation.base_losses": base_losses,
        "anchor_observation.candidate_losses": candidate_losses,
        "anchor_observation.mean_loss_delta": _coerce_value(mean_loss_delta),
        "anchor_observation.worst_loss_delta": _coerce_value(worst_loss_delta),
    }
    return out


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def build_full_feature_row(
    *,
    tel: dict,
    broken: dict | None,
    candidate_ctx: dict,
    run_ctx: dict,
) -> dict:
    """Assemble ALL 136 feature_registry.FEATURE_BY_NAME fields for one probed
    candidate. Returns a dict whose key set is EXACTLY
    ``feature_registry.FEATURE_BY_NAME.keys()`` -- see ``test_full_feature_row.py``
    for the coverage contract, which is the actual correctness check (not
    this docstring).

    Parameters are keyword-only to make call sites self-documenting:
      * ``tel``             -- raw probe telemetry dict (per-rung or final);
      * ``broken``          -- the ``flags`` dict from ``objective_broken``;
                                may be None (the metrics module derives
                                ``dead_gradient`` independently then);
      * ``candidate_ctx``   -- per-candidate dict carrying ``spec`` +
                                ``metadata`` (random_legos' ``_metadata``)
                                + ``cost`` (probe-time cost block);
      * ``run_ctx``         -- event-level dict carrying ``base_context`` /
                                ``nuisance`` / ``cost_budget_id`` /
                                ``anchor_observation`` keys.

    The row's key set is read LIVE from ``FEATURE_BY_NAME`` (the registry's
    canonical dict) on every call. Adding/removing/renaming a field in the
    registry triggers the coverage test's failure on the next run -- no
    silent desync.
    """
    row: dict[str, Any] = {}
    # The four derived families (loss / gradient / optimizer / gate):
    row.update(_extract_loss_gradient_optimizer_gate(tel, broken))
    # The three input-driven families (genome / cost / nuisance):
    # ``_extract_genome`` now needs ``run_ctx`` (F7-fix: ``lego_param_frac``
    # is computed from ``run_ctx["base_context"]["base_param_count"]``).
    row.update(_extract_genome(candidate_ctx, run_ctx))
    row.update(_extract_cost(candidate_ctx, run_ctx))
    row.update(_extract_nuisance(run_ctx))
    # The two explicitly-no-op families (selection / retention):
    row.update(_extract_selection())
    row.update(_extract_retention(candidate_ctx, run_ctx))
    # Mechanical coverage: the row's key set MUST equal the registry's live
    # ``FEATURE_BY_NAME`` keys -- fail LOUDLY here too (the test is the
    # primary line of defense, but a runtime check catches any drift the
    # test ever misses).
    expected = set(fr.FEATURE_BY_NAME.keys())
    actual = set(row.keys())
    if actual != expected:
        missing = expected - actual
        extra = actual - expected
        raise AssertionError(
            f"build_full_feature_row key set drift: missing={sorted(missing)} "
            f"extra={sorted(extra)}"
        )
    # Stamp the row-kind + builder version so downstream parsers can route
    # this row type distinctly from the existing ``candidate`` rows. The
    # ``row_kind`` is the recorder's existing discriminator -- we add the
    # SECOND value here; existing parsers ignore unknown values.
    row["row_kind"] = CAMPAIGN_ROW_KIND
    row["builder_id"] = CAMPAIGN_BUILDER_ID
    row["selection_null_reason"] = SELECTION_NULL_REASON
    return row


def expected_field_count() -> int:
    """The 136-unique-name target, read live (not hardcoded). For tests
    that want to assert a numeric equality on the size of the contract."""
    return len(fr.FEATURE_BY_NAME)


__all__ = [
    "build_full_feature_row",
    "expected_field_count",
    "CAMPAIGN_ROW_KIND",
    "CAMPAIGN_BUILDER_ID",
    "SELECTION_NULL_REASON",
]
