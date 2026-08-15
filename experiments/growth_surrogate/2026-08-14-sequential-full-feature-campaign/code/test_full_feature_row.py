"""Tests for the full-feature (136-field) candidate row builder.

This is the SPEC's "kusursuz" contract: every probed candidate's row
must carry EXACTLY the 136 unique names in
``feature_registry.FEATURE_BY_NAME`` (read live -- not hardcoded), no
more, no less. The test below is the actual flawlessness gate: it
fails LOUD on any future gap, mechanically, not by periodic manual
review.

Also tested: the degenerate case (empty tel, broken=None, minimal ctx)
must still produce a row with all 136 fields present (each ``None`` or
empty list), and a real-data row's loss / gradient family values must
NOT all be ``None`` (proves the metrics pipeline actually flows data,
not just placeholder scaffolding).

Strict marker: ``unit``. All tests run in the torch-free sandbox
(``feature_registry`` / ``metrics`` / ``full_feature_row`` have no
``torch`` import at module load).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_CODE_DIR = str(Path(__file__).resolve().parent)
# Set up the cross-experiment sys.path import (``full_feature_row`` injects
# the surrogate code dir at import time; do the same here so direct imports
# of ``feature_registry`` / ``metrics`` resolve).
_SURROGATE_CODE = (
    Path(__file__).resolve().parents[2]
    / "2026-07-06-probe-discrimination"
    / "code"
)
for _p in (_CODE_DIR, str(_SURROGATE_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import feature_registry as fr  # noqa: E402
import metrics as M  # noqa: E402

from full_feature_row import (  # noqa: E402
    CAMPAIGN_ROW_KIND,
    SELECTION_NULL_REASON,
    build_full_feature_row,
    expected_field_count,
)


# ---------------------------------------------------------------------------
# Fixtures: minimal ctx dicts that every test reuses. Built around a 1-layer
# softmax Lego so ``trajectory_features`` has enough data to populate its
# derived scalars (it needs ``>= 4`` finite loss points for slopes).
# ---------------------------------------------------------------------------


class _FakeSpec:
    """A duck-typed ``LegoSpec`` -- ``full_feature_row`` does NOT import
    ``evolutionai.core.interfaces.lego.LegoSpec`` (PURE-lane module); it
    uses ``getattr`` so any object exposing the right attributes works.
    """

    name = "fake_candidate_001"
    layers = (
        {
            "attention": "softmax",
            "position": "rope",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
            "ffn_hidden_mult": 4.0,
        },
    )
    hyper_ports = (3,)
    gate_type = "plastic"


def _healthy_tel() -> dict:
    """A tel dict that has every series ``metrics.all_features`` /
    ``trajectory_features`` reads from. Values are finite and >= 4 steps so
    the slope features populate. The cost block is per-candidate; the
    base_context block is per-run and goes in ``run_ctx``."""
    grown = [2.5 - i * 0.01 for i in range(20)]
    base = [3.0] * 20
    return {
        "construct_error": None,
        "identity_pass": True,
        "gate_delta": 0.001,
        "crn_base_loss_series": base,
        "crn_grown_loss_series": grown,
        "crn_delta_series": [g - b for g, b in zip(grown, base)],
        "island_grad_rms_series": [0.5] * 20,
        "island_grad_alive_ratio": 1.0,
        "island_layer_grad_rms_series": [[0.5, 0.5]] * 20,
        "xz_rel_dist_series": [0.01] * 20,
        "gate_value_series": [0.5] * 20,
        "cost": {
            "step_time": 0.05,
            "peak_reserved_memory_bytes": 100 * 1024 * 1024,
            "optimizer_state_bytes": 50 * 1024 * 1024,
            "peak_vram": 0.5,
            "trainable_param_count": 3_000_000,
            "optimizer_state_origin": "adamw",
            "cost_budget_id": "scale_0_5",
            "flops_per_token": 1e9,
            "tokens_to_target_improvement": 1e7,
        },
        "max_loss_spike": 0.5,
        "island_param_count": 3_000_000,
        "base_loss": 3.0,
        "attached_loss": 2.5,
        "attached_loss_source": "exact_pre_step",
        "steps_run": 20,
        "steps_completed": 20,
    }


def _healthy_broken() -> dict:
    return dict.fromkeys(
        ("construct_fail", "identity_fail", "gate_delta_fail",
         "diverge", "dead_gradient", "loss_spike"),
        False,
    )


def _healthy_candidate_ctx() -> dict:
    return {
        "spec": _FakeSpec(),
        "metadata": {
            "trainable_param_count": 3_000_000,
            "depth": 1,
            "attention_sequence": ["softmax"],
            "position_sequence": ["rope"],
            "ffn_kind_sequence": ["swiglu"],
            "ffn_hidden_mult_sequence": [4.0],
            "norm_sequence": ["pre_rms"],
            "hyper_ports": [3],
            "architecture_hash": "abc123",
            "generator_seed": 42,
            "generator_rule_id": "rl_v3",
            "mutation_family": "depth_add",
        },
        "cost": {
            "step_time": 0.05,
            "peak_reserved_memory_bytes": 100 * 1024 * 1024,
            "optimizer_state_bytes": 50 * 1024 * 1024,
            "peak_vram": 0.5,
        },
    }


def _healthy_run_ctx() -> dict:
    """A run_ctx carrying every ``nuisance`` / ``base_context.*`` field the
    registry names so the row's nuisance family is fully populated."""
    base = {
        "base_context.scale": 0.5,
        "base_context.base_param_count": 5_000_000,
        "base_context.base_tokens": 100_000,
        "base_context.precision": "bf16",
        "base_context.base_snapshot_id": "snap_001",
        "base_context.base_ckpt_sha256": "deadbeef",
        "base_context.parent_snapshot_id": None,
        "base_context.reference_scale": 1.0,
        "base_context.scale_path_id": "s0.5",
        "base_context.validation_status": "ok",
        "base_context.base_step": 1000,
        "base_context.corpus_id": "data_v1",
        "base_context.tokenizer_id": "tok_v1",
        "base_context.cost_budget_id": "scale_0_5",
        "base_context.resolved_arch.dim": 224,
        "base_context.resolved_arch.n_layers": 12,
        "base_context.resolved_arch.n_heads": 8,
        "base_context.resolved_arch.head_dim": 28,
        "base_context.resolved_arch.ffn_mult": 4.0,
        "base_context.resolved_arch.factorized_emb_rank": 0,
        "base_context.resolved_arch.seq_len": 1024,
        "base_context.optimizer.name": "adamw",
        "base_context.optimizer.lr": 3e-3,
        "base_context.optimizer.warmup_steps": 100,
        "base_context.optimizer.weight_decay": 0.1,
        "base_context.batch_plan.micro_batch": 4,
        "base_context.batch_plan.accum": 4,
        "base_context.batch_plan.seq_len": 1024,
        "base_context.fixed_base_val_loss.value": 2.5,
        "base_context.fixed_base_val_loss.availability": "measured",
        "base_context.fixed_base_val_loss.reason": None,
        "base_context.recent_train_loss_slope.value": -0.01,
        "base_context.recent_train_loss_slope.availability": "measured",
        "base_context.recent_train_loss_slope.reason": None,
        "base_context.recent_validation_loss_slope.value": -0.01,
        "base_context.recent_validation_loss_slope.availability": "measured",
        "base_context.recent_validation_loss_slope.reason": None,
        "base_context.saturation_summary.value": 0.85,
        "base_context.saturation_summary.availability": "measured",
        "base_context.saturation_summary.reason": None,
    }
    return {
        "base_context": base,
        "nuisance": {},
        "cost_budget_id": "scale_0_5",
        "anchor_observation": None,
    }


# ---------------------------------------------------------------------------
# SS2b acceptance: exact-coverage test (the actual "kusursuz" contract).
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_build_full_feature_row_covers_every_registered_feature():
    """Mutation target: add / remove / rename a field in either
    ``feature_registry.py`` or ``full_feature_row.py`` without updating
    the other -- this test must FAIL.

    The 136-unique-names target is read LIVE from
    ``feature_registry.FEATURE_BY_NAME`` (NOT hardcoded) so a future
    registry change can never silently desync the logger from its own
    source of truth. The recorder-side discriminator (``row_kind``) and
    the builder stamp (``builder_id`` / ``selection_null_reason``) are
    excluded from the equality check -- they are logger-side metadata,
    not registry fields.
    """
    row = build_full_feature_row(
        tel=_healthy_tel(),
        broken=_healthy_broken(),
        candidate_ctx=_healthy_candidate_ctx(),
        run_ctx=_healthy_run_ctx(),
    )
    expected = set(fr.FEATURE_BY_NAME.keys())
    actual = set(row.keys()) - {"row_kind", "builder_id", "selection_null_reason"}
    missing = expected - actual
    extra = actual - expected
    assert not missing and not extra, (
        f"row key set drift vs feature_registry.FEATURE_BY_NAME: "
        f"missing={sorted(missing)[:5]}{'...' if len(missing) > 5 else ''} "
        f"({len(missing)} total) "
        f"extra={sorted(extra)[:5]}{'...' if len(extra) > 5 else ''} "
        f"({len(extra)} total)"
    )
    assert len(actual & expected) == 136, (
        f"expected 136 unique registry fields; got {len(actual & expected)}"
    )


@pytest.mark.unit
def test_expected_field_count_is_136():
    """The registry's unique-name count must be 136 (the SPEC's ground-truth
    correction). Locking it in a test means a future registry change that
    moves the count back to 143 (or anywhere else) trips this test BEFORE
    the coverage test even gets a chance."""
    assert expected_field_count() == 136, (
        f"expected 136 unique names in FEATURE_BY_NAME; got {expected_field_count()}"
    )


@pytest.mark.unit
def test_build_full_feature_row_degenerate_inputs():
    """Empty tel + ``broken=None`` + minimal ctx dicts: every one of the 136
    fields is still present (correctly ``None`` or empty list), no
    exception escapes ``build_full_feature_row``. The recorder-side
    metadata fields (``row_kind``, ``builder_id``, ``selection_null_reason``)
    are stamped on every row regardless of input."""
    row = build_full_feature_row(
        tel={}, broken=None, candidate_ctx={}, run_ctx={},
    )
    expected = set(fr.FEATURE_BY_NAME.keys())
    actual = set(row.keys()) - {"row_kind", "builder_id", "selection_null_reason"}
    missing = expected - actual
    extra = actual - expected
    assert not missing and not extra, (
        f"degenerate row key set drift: missing={sorted(missing)} extra={sorted(extra)}"
    )
    # Raw series default to ``[]`` (not None) so the JSONL ``allow_nan=False``
    # contract holds; scalars default to ``None`` or the typed fallback.
    assert row["probe.crn_base_loss_series"] == []
    assert row["probe.island_grad_rms_series"] == []
    assert row["probe.gate_value_series"] == []
    assert row["features.loss_drop_vs_base_last"] is None
    assert row["features.gradient_summary.median"] is None
    assert row["selection_context.selection_reason"] is None
    # Selection family must ALL be None with the documented sentinel reason.
    for name in fr.predictor_eligible_names() or [r.name for r in fr.FEATURE_RECORDS
                                                  if r.family == "selection"]:
        if name.startswith("selection_context."):
            assert row[name] is None, (
                f"selection field {name} must default to None "
                f"(Phase-3-gated no-op); got {row[name]!r}"
            )
    # Recorder-side metadata is stamped regardless.
    assert row["row_kind"] == CAMPAIGN_ROW_KIND
    assert row["selection_null_reason"] == SELECTION_NULL_REASON


@pytest.mark.unit
def test_build_full_feature_row_real_data_flows_through():
    """A row built from a complete tel/candidate_ctx/run_ctx must have
    NON-NONE values in the loss / gradient / optimizer / gate families --
    the test proves the metrics pipeline actually flows data, not just
    placeholder scaffolding. Spot-checks 5 specific scalar fields; if any
    of these is None when the input is rich, the wiring is broken.
    """
    row = build_full_feature_row(
        tel=_healthy_tel(),
        broken=_healthy_broken(),
        candidate_ctx=_healthy_candidate_ctx(),
        run_ctx=_healthy_run_ctx(),
    )
    # Loss family: the trajectory drop is the headline number.
    assert row["features.loss_drop_vs_base_last"] is not None, (
        f"healthy probe must produce a non-None loss_drop_vs_base_last; "
        f"got {row['features.loss_drop_vs_base_last']!r}"
    )
    assert row["features.loss_drop_vs_base_last"] > 0, (
        f"improving probe must have positive loss_drop_vs_base_last; "
        f"got {row['features.loss_drop_vs_base_last']}"
    )
    # Gradient family: summary median mirrors the input island grad rms.
    assert row["features.gradient_summary.median"] == pytest.approx(0.5), (
        f"healthy probe must propagate island grad median; "
        f"got {row['features.gradient_summary.median']!r}"
    )
    assert row["features.island_grad_alive_ratio"] == pytest.approx(1.0)
    # Layer-grad summary: 2 layers (one per list element in the fake series).
    assert row["features.layer_grad_summary.n_layers"] == 2
    # Gate summary: final value mirrors the constant input series.
    assert row["features.gate_summary.final"] == pytest.approx(0.5)
    # Cost family: step_time / peak_vram are passed through verbatim.
    assert row["cost.step_time"] == pytest.approx(0.05)
    # Genome family: trainable_param_count comes from the candidate metadata.
    assert row["candidate_genome.trainable_param_count"] == 3_000_000


@pytest.mark.unit
def test_build_full_feature_row_selection_family_is_documented_no_op():
    """Phase-3-gated: every selection field is explicitly None, and the
    documented sentinel reason is stamped on the row. This is a DELIBERATE
    no-op, not a missing feature -- the test is the audit trail."""
    row = build_full_feature_row(
        tel=_healthy_tel(),
        broken=_healthy_broken(),
        candidate_ctx=_healthy_candidate_ctx(),
        run_ctx=_healthy_run_ctx(),
    )
    for name in [r.name for r in fr.FEATURE_RECORDS if r.family == "selection"]:
        assert row[name] is None, (
            f"selection family field {name} must be None (Phase-3 no-op); "
            f"got {row[name]!r}"
        )
    assert row["selection_null_reason"] == SELECTION_NULL_REASON


@pytest.mark.unit
def test_build_full_feature_row_retention_defaults_to_none_or_empty():
    """When ``run_ctx.anchor_observation`` is None (no regression check has
    run yet for this event, the SPEC's documented case), the 4 retention
    fields are either None (the deltas) or empty list (the storage-only
    series). NOT partial / NOT missing."""
    row = build_full_feature_row(
        tel=_healthy_tel(),
        broken=_healthy_broken(),
        candidate_ctx=_healthy_candidate_ctx(),
        run_ctx=_healthy_run_ctx(),   # anchor_observation=None
    )
    assert row["anchor_observation.base_losses"] == []
    assert row["anchor_observation.candidate_losses"] == []
    assert row["anchor_observation.mean_loss_delta"] is None
    assert row["anchor_observation.worst_loss_delta"] is None


@pytest.mark.unit
def test_build_full_feature_row_retention_propagates_when_present():
    """When ``run_ctx.anchor_observation`` DOES carry values (the regression
    checker has run for this event), they propagate into the row per SS2d
    (revision 2 corrected from revision 1's wrong mapping): the SCALAR
    ``pre_val`` / ``post_val`` pair is mapped into the schema as one-
    element lists, and ``mean_loss_delta`` / ``worst_loss_delta`` both
    equal ``(post_val - pre_val)``. The CONFIG thresholds
    (``regression_margin`` / ``val_regression_eps``) are NOT the retention
    family's source -- they are the margins the regression check compares
    the measured pre/post pair against."""
    run_ctx = _healthy_run_ctx()
    run_ctx["anchor_observation"] = {
        "pre_val": 2.5,
        "post_val": 2.6,
    }
    row = build_full_feature_row(
        tel=_healthy_tel(),
        broken=_healthy_broken(),
        candidate_ctx=_healthy_candidate_ctx(),
        run_ctx=run_ctx,
    )
    assert row["anchor_observation.base_losses"] == [2.5]
    assert row["anchor_observation.candidate_losses"] == [2.6]
    assert row["anchor_observation.mean_loss_delta"] == pytest.approx(0.1)
    assert row["anchor_observation.worst_loss_delta"] == pytest.approx(0.1)


@pytest.mark.unit
def test_build_full_feature_row_stamps_row_kind_and_builder_id():
    """The row must carry ``row_kind == CAMPAIGN_ROW_KIND`` so the
    recorder can route it as a SECOND row type alongside the existing
    ``candidate`` rows. ``builder_id`` is the version stamp."""
    row = build_full_feature_row(
        tel=_healthy_tel(),
        broken=_healthy_broken(),
        candidate_ctx=_healthy_candidate_ctx(),
        run_ctx=_healthy_run_ctx(),
    )
    assert row["row_kind"] == CAMPAIGN_ROW_KIND
    assert row["builder_id"] == "full_feature_row_1"


@pytest.mark.unit
def test_build_full_feature_row_coerces_nonfinite_to_none():
    """NaN / Inf in the cost block (per-candidate) must NOT propagate into
    the row as a non-finite literal -- the recorder's ``allow_nan=False``
    contract would crash, and a downstream parser must FAIL LOUDLY on it.
    The metrics module's own ``_finite`` already drops non-finite values
    from derived scalars; this test exercises the per-candidate cost path
    (the field ``build_full_feature_row`` itself owns)."""
    ctx = _healthy_candidate_ctx()
    ctx["cost"]["peak_vram"] = float("inf")
    ctx["cost"]["optimizer_state_bytes"] = float("nan")
    row = build_full_feature_row(
        tel=_healthy_tel(),
        broken=_healthy_broken(),
        candidate_ctx=ctx,
        run_ctx=_healthy_run_ctx(),
    )
    assert row["cost.peak_vram"] is None
    assert row["cost.optimizer_state_bytes"] is None


# ---------------------------------------------------------------------------
# Targeted tests for F1, F2, F7, F8 (fixlist rev4, 2026-08-15):
# "present but wrong" is the failure mode the previous coverage test
# let through. Each test below asserts the EXACT expected value on a
# realistic fixture -- not just "not None".
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_broken_flags_populated_from_health_verdict():
    """[F1] With a ``broken`` dict carrying MIXED True/False values
    (matching what ``tournament_recipe.py``'s ``_health()`` produces
    via ``objective_broken()``), every one of the 6 ``broken.*`` row
    keys carries the EXACT input value -- not ``None`` (the bug the
    coverage test let through). ``metrics.all_features()`` only
    surfaces ``broken.dead_gradient`` through ``trajectory_features``;
    the other 5 never appear in its output at all, so without the
    direct read the row carries ``None`` for 5 of 6 flags."""
    mixed = {
        "construct_fail": False,
        "identity_fail": True,
        "gate_delta_fail": False,
        "diverge": True,
        "dead_gradient": False,
        "loss_spike": True,
    }
    row = build_full_feature_row(
        tel=_healthy_tel(),
        broken=mixed,
        candidate_ctx=_healthy_candidate_ctx(),
        run_ctx=_healthy_run_ctx(),
    )
    # Exact-value match for every flag (not just "not None").
    assert row["broken.construct_fail"] is False
    assert row["broken.identity_fail"] is True
    assert row["broken.gate_delta_fail"] is False
    assert row["broken.diverge"] is True
    assert row["broken.dead_gradient"] is False
    assert row["broken.loss_spike"] is True


@pytest.mark.unit
def test_dead_gradient_aliases_match():
    """[F2] ``features.dead_gradient`` and ``broken.dead_gradient`` are
    declared via the SAME ``_recs(...)`` bulk helper with the SAME
    family/stage/origin/eligibility default -- structurally-identical
    registry entries under two different key namespaces
    (``feature_registry.py:212,244``). The deterministic rule: they
    carry the SAME value. On a fixture with a known True value the
    two row keys must match exactly."""
    broken = {
        "construct_fail": False, "identity_fail": False,
        "gate_delta_fail": False, "diverge": False,
        "dead_gradient": True, "loss_spike": False,
    }
    row = build_full_feature_row(
        tel=_healthy_tel(),
        broken=broken,
        candidate_ctx=_healthy_candidate_ctx(),
        run_ctx=_healthy_run_ctx(),
    )
    assert row["features.dead_gradient"] is True
    assert row["broken.dead_gradient"] is True
    assert row["features.dead_gradient"] == row["broken.dead_gradient"], (
        f"structurally-identical registry entries must carry the same "
        f"value; features={row['features.dead_gradient']!r} "
        f"broken={row['broken.dead_gradient']!r}"
    )


@pytest.mark.unit
def test_lego_param_frac_uses_base_param_count_not_dim():
    """[F6+F7] ``candidate_genome.lego_param_frac`` is computed as
    ``candidate.meta["trainable_param_count"] / run_ctx["base_context"]
    ["base_param_count"]`` -- the SAME value the row's own
    ``base_context.base_param_count`` field carries, NOT re-derived
    from ``base_spec.dim`` (the hidden dimension, NOT a param count;
    a 200x value confirms the denominator is the wrong field)."""
    run_ctx = _healthy_run_ctx()
    run_ctx["base_context"]["base_param_count"] = 1_000_000
    candidate_ctx = _healthy_candidate_ctx()
    candidate_ctx["metadata"]["trainable_param_count"] = 50_000
    row = build_full_feature_row(
        tel=_healthy_tel(),
        broken=_healthy_broken(),
        candidate_ctx=candidate_ctx,
        run_ctx=run_ctx,
    )
    # Exact arithmetic: 50_000 / 1_000_000 = 0.05
    assert row["candidate_genome.lego_param_frac"] == pytest.approx(0.05), (
        f"lego_param_frac must be trainable/base_param_count exactly; "
        f"got {row['candidate_genome.lego_param_frac']!r} (expected 0.05)"
    )
    # Specifically NOT a 200x value (the broken behaviour -- denominator
    # was ``base_spec.dim`` ~= 224, numerator was the raw trainable
    # count ~50_000, ratio ~200).
    assert row["candidate_genome.lego_param_frac"] < 1.0, (
        "lego_param_frac must be << 1.0 for any realistic candidate "
        "(the docked island is smaller than the base by construction)"
    )


@pytest.mark.unit
def test_retention_fields_use_round_log_boundary_not_config_thresholds():
    """[F8] The retention family carries the SPEC's SS2d-corrected
    MEASURED pre/post pair (revision 2 -- revision 1 wrongly cited
    ``regression_margin`` / ``val_regression_eps``, the CONFIG
    thresholds, as the retention family's source). The
    implementation must read the SCALAR ``pre_val`` / ``post_val``
    pair from ``run_ctx.anchor_observation`` -- NOT the
    ``base_losses`` / ``candidate_losses`` / ``mean_loss_delta`` /
    ``worst_loss_delta`` keys (those were revision 1's wrong names).

    The fixture sets ``pre_val`` / ``post_val`` to specific numbers
    that DIFFER from any plausible ``regression_margin`` /
    ``val_regression_eps`` constant, so the test would FAIL LOUD if
    the implementation reads the wrong source."""
    run_ctx = _healthy_run_ctx()
    # Specific values that no config threshold would coincidentally match.
    run_ctx["anchor_observation"] = {
        "pre_val": 3.14159,
        "post_val": 2.71828,
    }
    # The wrong-source (config thresholds) the implementation
    # previously read; included here so the test would notice if the
    # code accidentally reverts to reading them.
    run_ctx["anchor_observation"]["regression_margin"] = 0.999
    run_ctx["anchor_observation"]["val_regression_eps"] = 0.999
    row = build_full_feature_row(
        tel=_healthy_tel(),
        broken=_healthy_broken(),
        candidate_ctx=_healthy_candidate_ctx(),
        run_ctx=run_ctx,
    )
    # Per SS2d: base_losses=[pre_val], candidate_losses=[post_val],
    # mean_loss_delta = worst_loss_delta = (post_val - pre_val).
    assert row["anchor_observation.base_losses"] == [3.14159], (
        f"base_losses must equal [pre_val]; "
        f"got {row['anchor_observation.base_losses']!r}"
    )
    assert row["anchor_observation.candidate_losses"] == [2.71828], (
        f"candidate_losses must equal [post_val]; "
        f"got {row['anchor_observation.candidate_losses']!r}"
    )
    expected_delta = 2.71828 - 3.14159
    assert row["anchor_observation.mean_loss_delta"] == pytest.approx(expected_delta), (
        f"mean_loss_delta must be (post_val - pre_val); "
        f"got {row['anchor_observation.mean_loss_delta']!r} "
        f"(expected {expected_delta})"
    )
    assert row["anchor_observation.worst_loss_delta"] == pytest.approx(expected_delta), (
        f"worst_loss_delta must equal mean_loss_delta (single observation); "
        f"got {row['anchor_observation.worst_loss_delta']!r}"
    )
    # Specifically NOT the config thresholds.
    assert row["anchor_observation.mean_loss_delta"] != pytest.approx(0.999), (
        "mean_loss_delta must NOT equal the regression_margin config threshold; "
        "that's the bug F8 fixes"
    )
    assert row["anchor_observation.worst_loss_delta"] != pytest.approx(0.999), (
        "worst_loss_delta must NOT equal the val_regression_eps config threshold"
    )
