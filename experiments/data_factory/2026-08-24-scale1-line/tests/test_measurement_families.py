"""The measurement families of protocol sections 5.B, 5.E and 5.F, plus the
fixed probe region of section 8.7.

These are the families that do not exist in the current probe at all -- of 112
predictor-eligible fields measured on a live run, 46 were constant and 38
permanently null. Everything here has to work before collection starts, so it
is tested before anything is collected.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scale1_line.capability_probe import (
    CHANCE_BASELINE,
    SetScore,
    LARGE_SET_NAMES,
    POOLED_TURKISH_NAME,
    SMALL_SET_NAMES,
    as_row_block,
    is_adequately_powered,
    load_pairs,
    pool_turkish,
    score_set,
    sets_for_horizon,
    standard_error,
)
from scale1_line.cost_model import (
    as_cost_block,
    build as build_cost_model,
    decompose_memory,
)
from scale1_line.representation_probe import (
    effective_rank,
    input_output_cosine,
    measure,
    measure as measure_representation,
    relative_residual_norm,
)
from scale1_line.retention_probe import (
    ANCHOR_PLAN_ID,
    AnchorPlan,
    BaseAnchorCache,
    observe,
    plan_from_validation_stream,
)
from scale1_line.preregistration import ANCHOR_BATCH_COUNT
from scale1_line.capture_schedule import capture_steps
from scale1_line.probe_region import ProbeRegion
from scale1_line.row_contract import (
    CAPABILITY_POOLED_SET,
    AnchorStatus,
    Horizon,
    capability_sets_for_horizon,
    unmeasurable_capability_observation,
    unmeasurable_representation_observation,
    unscheduled_capability_observation,
    unscheduled_representation_observation,
    validate_row,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
MINIMAL_PAIRS = REPO_ROOT / "data" / "eval_minimal_pairs"


# --------------------------------------------------------------------------
# The fixed probe region
# --------------------------------------------------------------------------


class _FakeCorpus:
    """A corpus-shaped stand-in for the region's arithmetic.

    Not a stand-in for the GPU pipeline -- protocol H13 is about the pipeline
    under test, and what is under test here is index arithmetic. The region is
    also exercised against the real corpus in the B-0 gate's environment.
    """

    def __init__(self, tokens: int, seq_len: int) -> None:
        self._tokens = tokens
        self.seq_len = seq_len
        self.seen: list[list[int]] = []

    def max_window_start(self) -> int:
        return self._tokens - self.seq_len - 1

    def batch_from_starts(self, starts):
        self.seen.append([int(s) for s in starts])
        return starts, starts


def test_every_probe_window_stays_inside_the_declared_region():
    corpus = _FakeCorpus(tokens=1_000_000, seq_len=256)
    region = ProbeRegion(corpus, token_start=500_000, token_end=600_000)
    for seed in range(50):
        drawn = region.batch(batch_size=16, seed=seed)
        starts = drawn.starts
        assert min(starts) >= 500_000
        # A window starting here reads seq_len + 1 tokens; none may pass the end.
        assert max(starts) + 256 + 1 <= 600_000


def test_the_same_seed_returns_byte_identical_windows():
    """The base arm and the candidate arm must see the SAME text, or the drop
    measures the text rather than the block."""
    corpus = _FakeCorpus(tokens=1_000_000, seq_len=256)
    region = ProbeRegion(corpus, token_start=0, token_end=900_000)
    first = region.batch(batch_size=8, seed=11)
    again = region.batch(batch_size=8, seed=11)
    other = region.batch(batch_size=8, seed=12)
    assert first.starts == again.starts
    assert first.starts != other.starts


def test_the_region_is_the_same_for_every_event():
    corpus = _FakeCorpus(tokens=1_000_000, seq_len=256)
    region = ProbeRegion(corpus, token_start=100_000, token_end=200_000)
    bounds = region.bounds.as_dict()
    for seed in range(20):
        starts = region.batch(batch_size=4, seed=seed).starts
        assert min(starts) >= bounds["first_window_start"]
        assert max(starts) <= bounds["last_window_start"]


def test_a_region_too_small_for_one_window_is_refused():
    corpus = _FakeCorpus(tokens=1_000_000, seq_len=256)
    with pytest.raises(ValueError, match="no complete window"):
        ProbeRegion(corpus, token_start=999_000, token_end=999_100)


def test_the_consumed_fraction_is_a_bounded_covariate():
    corpus = _FakeCorpus(tokens=1_000_000, seq_len=256)
    region = ProbeRegion(corpus, token_start=0, token_end=900_000)
    assert region.consumed_fraction(
        tokens_consumed=500, corpus_tokens=1_000
    ) == pytest.approx(0.5)
    assert region.consumed_fraction(tokens_consumed=5_000, corpus_tokens=1_000) == 1.0


# --------------------------------------------------------------------------
# Retention anchors
# --------------------------------------------------------------------------


def _plan() -> AnchorPlan:
    payload = {
        "seed": 0,
        "seq_len": 256,
        "batch_size": 4,
        "n_batches": 12,
        "starts": [[i * 4 + j for j in range(4)] for i in range(12)],
    }
    return plan_from_validation_stream(payload)


def test_the_plan_takes_the_first_eight_validation_batches():
    plan = _plan()
    assert plan.n_anchors == ANCHOR_BATCH_COUNT
    assert plan.plan_id == ANCHOR_PLAN_ID
    assert plan.starts[0] == (0, 1, 2, 3)


def test_a_short_validation_stream_is_refused_rather_than_padded():
    payload = {"seed": 0, "seq_len": 256, "starts": [[0, 1]] * 3}
    with pytest.raises(ValueError, match="fewer than"):
        plan_from_validation_stream(payload)


def test_the_fingerprint_round_trips_and_changes_with_the_plan():
    plan = _plan()
    assert plan.fingerprint == _plan().fingerprint
    changed = AnchorPlan(starts=plan.starts[:-1], seq_len=plan.seq_len)
    assert changed.fingerprint != plan.fingerprint


def test_the_base_cache_recomputes_when_either_key_changes():
    cache = BaseAnchorCache()
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return [1.0] * 8

    plan = _plan()
    cache.get_or_compute(plan=plan, base_checkpoint_sha256="aaa", compute=compute)
    cache.get_or_compute(plan=plan, base_checkpoint_sha256="aaa", compute=compute)
    assert calls["n"] == 1, "the same plan and snapshot must hit the cache"

    cache.get_or_compute(plan=plan, base_checkpoint_sha256="bbb", compute=compute)
    assert calls["n"] == 2, "a new base must not reuse the old base's losses"

    other = AnchorPlan(starts=plan.starts[:-1], seq_len=plan.seq_len)
    cache.get_or_compute(plan=other, base_checkpoint_sha256="aaa", compute=compute)
    assert calls["n"] == 3, "a new plan is different text and must recompute"


def test_a_positive_delta_means_the_candidate_is_worse():
    """The sign convention, asserted rather than commented."""
    block = observe(
        plan=_plan(),
        base_losses=[2.0] * 8,
        candidate_losses=[2.5] * 8,
        horizon=50,
        base_checkpoint_sha256="aaa",
    )
    assert block["status"] == AnchorStatus.MEASURED.value
    assert block["mean_loss_delta"] == pytest.approx(0.5)
    assert block["improved_anchor_fraction"] == pytest.approx(0.0)

    better = observe(
        plan=_plan(),
        base_losses=[2.0] * 8,
        candidate_losses=[1.5] * 8,
        horizon=50,
        base_checkpoint_sha256="aaa",
    )
    assert better["mean_loss_delta"] == pytest.approx(-0.5)
    assert better["improved_anchor_fraction"] == pytest.approx(1.0)


def test_the_worst_delta_is_the_single_worst_anchor():
    block = observe(
        plan=_plan(),
        base_losses=[2.0] * 8,
        candidate_losses=[1.9] * 7 + [5.0],
        horizon=125,
        base_checkpoint_sha256="aaa",
    )
    assert block["worst_loss_delta"] == pytest.approx(3.0)
    assert block["improved_anchor_fraction"] == pytest.approx(7 / 8)


def test_a_diverged_candidate_is_marked_attempted_not_unscheduled():
    """A real collection may never leave a scheduled horizon unmeasured; the
    row contract enforces the difference."""
    block = observe(
        plan=_plan(),
        base_losses=[2.0] * 8,
        candidate_losses=None,
        horizon=400,
        base_checkpoint_sha256="aaa",
        diverged=True,
    )
    assert block["status"] == AnchorStatus.NOT_MEASURED_DIVERGED.value
    assert block["mean_loss_delta"] is None


def test_the_suite_is_not_scheduled_at_the_proposal_stage():
    block = observe(
        plan=_plan(),
        base_losses=[2.0] * 8,
        candidate_losses=[2.0] * 8,
        horizon=int(Horizon.PROPOSAL),
        base_checkpoint_sha256="aaa",
    )
    assert block["status"] == AnchorStatus.NOT_SCHEDULED.value


def test_misaligned_anchor_arms_are_refused():
    with pytest.raises(ValueError, match="aligned"):
        observe(
            plan=_plan(),
            base_losses=[2.0] * 8,
            candidate_losses=[2.0] * 7,
            horizon=50,
            base_checkpoint_sha256="aaa",
        )


def test_an_anchor_block_passes_the_row_contract():
    row = {
        "dataset_schema_version": 7,
        "row_contract_id": "scale1_line_row_v2",
        "candidate_id": "cand_0",
        "N": 50,
        "candidate_genome": {"architecture_hash": "h", "layers": [{}]},
        "base_context": {},
        "selection_context": {
            "source": "top",
            "selection_policy_id": "p",
            "selection_reason": "top",
            "lane": "top",
            "selected_for_horizon": 50,
            "candidate_pool_size": 100,
            "eligible_pool_size": 100,
            "source_quota": 24,
            "inclusion_probability": None,
            "cumulative_inclusion_probability": None,
            "probability_origin": "deterministic_rank_selection",
            "stratum_shortfall": 0,
            "diversity_signature": None,
            "attempt_index": 0,
            "predictor_eligible": False,
            "decision_input_horizon": None,
            "decision_id": None,
        },
        "observation_context": {"stage_value": 50},
        "anchor_observation": observe(
            plan=_plan(),
            base_losses=[2.0] * 8,
            candidate_losses=[1.9] * 8,
            horizon=50,
            base_checkpoint_sha256="aaa",
        ),
        "hard_broken": False,
        "quarantined": False,
        "objective_broken": False,
        "broken": {"loss_spike": False},
        "recovery": {"criterion_id": "joint_recovery_1", "recovered": False},
        "cost": as_cost_block(
            memory_trace=_memory_trace(),
            analytic=build_cost_model(
                attention_kind="softmax",
                ffn_kind="swiglu",
                dim=192,
                n_heads=4,
                head_dim=48,
                ffn_hidden_mult=4.0,
                depth=1,
                seq_len=1_024,
                trainable_params=250_000,
            ),
            measured={
                "step_time_mean_seconds": 0.01,
                "step_time_std_seconds": 0.001,
                "throughput_tokens_per_second": 1_000.0,
                "forward_only_latency_seconds": 0.004,
            },
            memory=decompose_memory(
                peak_reserved_bytes=6_000_000_000,
                parameter_bytes=400_000_000,
                optimizer_state_bytes=800_000_000,
            ),
        ),
        # N50 schedules no capability sets; the representation family runs
        # wherever a candidate is docked, which includes the screen.
        "probe": _probe_block(50),
        "capability": unscheduled_capability_observation(50),
        "representation": _measured_representation(50),
        "growth_moment": _growth_moment(),
    }
    ok, why = validate_row(row)
    assert ok, why


# --------------------------------------------------------------------------
# Capability
# --------------------------------------------------------------------------


def test_the_schedule_matches_the_protocol():
    assert sets_for_horizon(Horizon.N50) == ()
    assert sets_for_horizon(Horizon.N125) == SMALL_SET_NAMES
    assert sets_for_horizon(Horizon.N400) == SMALL_SET_NAMES + LARGE_SET_NAMES
    assert sets_for_horizon(Horizon.N1000) == SMALL_SET_NAMES + LARGE_SET_NAMES


def test_the_real_minimal_pair_sets_are_present_and_the_sizes_are_what_we_think():
    if not MINIMAL_PAIRS.exists():
        pytest.skip(f"minimal-pair sets not present at {MINIMAL_PAIRS}")
    sizes = {
        name: len(load_pairs(MINIMAL_PAIRS, name))
        for name in SMALL_SET_NAMES + LARGE_SET_NAMES
    }
    assert sizes == {
        "makulluk_tr": 28,
        "dunya_bilgisi_tr": 24,
        "tutarlilik_tr": 20,
        "winograd_tr": 21,
        "blimp": 1340,
        "turblimp": 800,
    }
    # The power argument this line states up front rests on these numbers.
    assert sum(sizes[name] for name in SMALL_SET_NAMES) == 93


def test_a_perfect_scorer_and_a_reversed_one_bracket_the_range():
    pairs = [{"good": f"g{i}", "bad": f"b{i}"} for i in range(10)]

    def perfect(texts):
        return [1.0 if text.startswith("g") else 0.0 for text in texts]

    def reversed_scorer(texts):
        return [0.0 if text.startswith("g") else 1.0 for text in texts]

    assert score_set(name="t", pairs=pairs, score_texts=perfect).accuracy == 1.0
    assert (
        score_set(name="t", pairs=pairs, score_texts=reversed_scorer).accuracy == 0.0
    )


def test_a_pair_that_cannot_be_scored_is_excluded_not_counted_wrong():
    """An unmeasurable pair is not a wrong answer."""
    pairs = [{"good": "g0", "bad": "b0"}, {"good": "g1", "bad": "b1"}]

    def scorer(texts):
        return [1.0, 0.0, float("nan"), 0.0]

    score = score_set(name="t", pairs=pairs, score_texts=scorer)
    assert score.n_pairs == 2
    assert score.n_scored == 1
    assert score.accuracy == 1.0


def test_every_score_carries_its_own_n_and_standard_error():
    pairs = [{"good": f"g{i}", "bad": f"b{i}"} for i in range(20)]
    score = score_set(
        name="tutarlilik_tr",
        pairs=pairs,
        score_texts=lambda texts: [
            1.0 if text.startswith("g") else 0.0 for text in texts
        ],
    )
    assert score.n_scored == 20
    assert score.chance_baseline == CHANCE_BASELINE
    assert score.standard_error is not None


def test_the_small_turkish_sets_are_marked_underpowered():
    """At 20-28 pairs a single reading cannot separate an effect from noise,
    and the row has to say so rather than leave it to be remembered."""
    for n in (20, 21, 24, 28):
        assert not is_adequately_powered(n)
    assert is_adequately_powered(800)
    assert is_adequately_powered(1340)
    # The stated standard error near chance at these sizes.
    assert standard_error(0.5, 25) == pytest.approx(0.1, abs=0.01)
    assert standard_error(0.5, 93) == pytest.approx(0.05, abs=0.01)


def test_the_pooled_turkish_score_is_the_primary_signal_and_pools_by_pair():
    scores = [
        score_set(
            name=name,
            pairs=[{"good": f"g{i}", "bad": f"b{i}"} for i in range(n)],
            score_texts=lambda texts, hit=hit: [
                (1.0 if (index // 2) < hit and text.startswith("g") else 0.0)
                for index, text in enumerate(texts)
            ],
        )
        for name, n, hit in (
            ("makulluk_tr", 28, 28),
            ("dunya_bilgisi_tr", 24, 0),
            ("tutarlilik_tr", 20, 20),
            ("winograd_tr", 21, 0),
        )
    ]
    pooled = pool_turkish(scores)
    assert pooled.name == POOLED_TURKISH_NAME
    assert pooled.n_scored == 93
    # 48 of 93 correct -- a pair-weighted pool, not the mean of four accuracies
    # (which would have been 0.5 exactly).
    assert pooled.accuracy == pytest.approx(48 / 93)
    assert pooled.accuracy != pytest.approx(0.5)


def test_the_row_block_cannot_carry_diagnostics_without_the_pooled_signal():
    scores = [
        score_set(
            name=name,
            pairs=[{"good": "g", "bad": "b"}],
            score_texts=lambda texts: [1.0, 0.0],
        )
        for name in SMALL_SET_NAMES
    ]
    block = as_row_block(scores)
    assert POOLED_TURKISH_NAME in block["sets"]
    assert block["primary_turkish_signal"] == POOLED_TURKISH_NAME
    assert set(block["diagnostic_only"]) == set(SMALL_SET_NAMES)
    assert block["absolute_accuracy_may_be_contaminated"] is True


def test_a_scorer_returning_the_wrong_count_is_refused():
    with pytest.raises(ValueError, match="scores for"):
        score_set(
            name="t",
            pairs=[{"good": "g", "bad": "b"}],
            score_texts=lambda texts: [1.0],
        )


# --------------------------------------------------------------------------
# Representation effect
# --------------------------------------------------------------------------


def test_a_pass_through_block_is_visible_as_one():
    """The question this family exists to answer."""
    activation = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    effect = measure(activation, activation)
    assert effect.input_output_cosine == pytest.approx(1.0)
    assert effect.relative_residual_norm == pytest.approx(0.0)


def test_a_block_that_only_rescales_is_caught_by_the_residual_not_the_cosine():
    activation = [[1.0, 2.0], [3.0, 4.0]]
    scaled = [[2.0, 4.0], [6.0, 8.0]]
    assert input_output_cosine(activation, scaled) == pytest.approx(1.0)
    assert relative_residual_norm(activation, scaled) == pytest.approx(1.0)


def test_a_transforming_block_moves_both_numbers():
    effect = measure([[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]])
    assert effect.input_output_cosine == pytest.approx(0.0)
    assert effect.relative_residual_norm > 1.0


def test_a_zero_side_is_undefined_rather_than_zero():
    assert input_output_cosine([[0.0, 0.0]], [[1.0, 1.0]]) is None
    assert relative_residual_norm([[0.0, 0.0]], [[1.0, 1.0]]) is None


def test_effective_rank_reads_the_width_actually_used():
    isotropic = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert effective_rank(isotropic) == pytest.approx(3.0, rel=1e-6)

    collapsed = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    assert effective_rank(collapsed) == pytest.approx(1.0, rel=1e-6)

    partial = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    rank = effective_rank(partial)
    assert 1.0 < rank < 3.0


def test_mismatched_shapes_are_refused():
    with pytest.raises(ValueError, match="same shape"):
        input_output_cosine([[1.0, 2.0]], [[1.0]])


# --------------------------------------------------------------------------
# What the row contract REFUSES.
#
# These are the tests that make the wiring real. Without them the three
# families could be unplugged from the probe runner tomorrow and every other
# test in this suite would still be green, because every other test asserts
# that a record exists rather than that a measurement happened.
# --------------------------------------------------------------------------


def _measured_cost():
    return as_cost_block(
        memory_trace=_memory_trace(),
        analytic=build_cost_model(
            attention_kind="softmax",
            ffn_kind="swiglu",
            dim=192,
            n_heads=4,
            head_dim=48,
            ffn_hidden_mult=4.0,
            depth=1,
            seq_len=1_024,
            trainable_params=250_000,
        ),
        measured={
            "step_time_mean_seconds": 0.01,
            "step_time_std_seconds": 0.001,
            "throughput_tokens_per_second": 1_000.0,
            "forward_only_latency_seconds": 0.004,
        },
        memory=decompose_memory(
            peak_reserved_bytes=6_000_000_000,
            parameter_bytes=400_000_000,
            optimizer_state_bytes=800_000_000,
        ),
    )


def _measured_capability(horizon):
    names = [
        name
        for name in capability_sets_for_horizon(horizon)
        if name != CAPABILITY_POOLED_SET
    ]
    return as_row_block(
        [
            SetScore(
                name=name,
                n_pairs=24,
                n_scored=24,
                accuracy=0.6,
                chance_baseline=0.5,
                standard_error=0.1,
                delta_vs_base=0.02,
                adequately_powered=False,
            )
            for name in names
        ]
    )


def _contract_row(horizon=125, **overrides):
    """A row that validates, so each test below can break exactly one thing."""
    row = {
        "dataset_schema_version": 7,
        "row_contract_id": "scale1_line_row_v2",
        "candidate_id": "cand_0",
        "N": horizon,
        "candidate_genome": {"architecture_hash": "h", "layers": [{}]},
        "base_context": {},
        "selection_context": {
            "source": "top",
            "selection_policy_id": "p",
            "selection_reason": "top",
            "lane": "top",
            "selected_for_horizon": horizon,
            "candidate_pool_size": 100,
            "eligible_pool_size": 100,
            "source_quota": 24,
            "inclusion_probability": None,
            "cumulative_inclusion_probability": None,
            "probability_origin": "deterministic_rank_selection",
            "stratum_shortfall": 0,
            "diversity_signature": None,
            "attempt_index": 0,
            "predictor_eligible": False,
            "decision_input_horizon": None,
            "decision_id": None,
        },
        "observation_context": {"stage_value": horizon},
        "anchor_observation": observe(
            plan=_plan(),
            base_losses=[2.0] * 8,
            candidate_losses=[1.9] * 8,
            horizon=horizon,
            base_checkpoint_sha256="aaa",
        ),
        "probe": _probe_block(horizon),
        "hard_broken": False,
        "quarantined": False,
        "objective_broken": False,
        "broken": {"loss_spike": False},
        "recovery": {"criterion_id": "joint_recovery_1", "recovered": False},
        "cost": _measured_cost(),
        "growth_moment": _growth_moment(),
        "capability": _measured_capability(horizon),
        "representation": _measured_representation(horizon),
    }
    row.update(overrides)
    return row


def _captures(horizon):
    """The full section 9.6 schedule, as a completed probe must carry it."""
    return [
        {
            "step_index": step,
            "status": "measured",
            "reason": "",
            "input": {
                "digest": f"in{step:029d}",
                "schema_id": "representation/activation_input",
                "shape": [256, 2],
                "dtype": "float32_base64",
                "byte_length": 32,
            },
            "output": {
                "digest": f"out{step:028d}",
                "schema_id": "representation/activation_output",
                "shape": [256, 2],
                "dtype": "float32_base64",
                "byte_length": 32,
            },
        }
        for step in capture_steps(int(horizon))
    ]


def _measured_representation(horizon):
    block = measure_representation(*_activation_sample()).as_row_block()
    block["captures"] = _captures(horizon)
    return block


def test_the_baseline_contract_row_validates():
    """The control. Every refusal below is only meaningful because this passes."""
    ok, why = validate_row(_contract_row())
    assert ok, why


def test_a_row_that_skipped_a_scheduled_capability_suite_is_refused():
    row = _contract_row(capability=unscheduled_capability_observation(125))
    ok, why = validate_row(row)
    assert not ok
    assert "never leave it not_scheduled" in why


def test_a_row_missing_one_scheduled_set_is_refused():
    """Three of four is the shape this failure actually takes: a suite that
    ran and quietly dropped a set reads as a complete measurement."""
    row = _contract_row()
    del row["capability"]["sets"]["winograd_tr"]
    ok, why = validate_row(row)
    assert not ok
    assert "winograd_tr" in why


def test_a_set_scored_over_no_pairs_is_refused():
    row = _contract_row()
    row["capability"]["sets"]["winograd_tr"]["n_pairs"] = 0
    ok, why = validate_row(row)
    assert not ok
    assert "positive count" in why


def test_a_completed_probe_may_not_claim_a_family_was_unmeasurable():
    """The load-bearing rule. A candidate that trained for its full horizon
    demonstrably had a network to look at, so an empty family there is a
    SKIPPED measurement wearing the label of an impossible one."""
    row = _contract_row(
        capability=unmeasurable_capability_observation("no scorer was injected")
    )
    ok, why = validate_row(row)
    assert not ok
    assert "COMPLETED" in why


def test_an_unmeasurable_family_must_carry_a_reason():
    row = _contract_row(
        probe=_unbuilt_probe_block(125),
        capability=unmeasurable_capability_observation(""),
    )
    ok, why = validate_row(row)
    assert not ok
    assert "requires a reason" in why


def test_a_row_that_skipped_the_representation_family_is_refused():
    row = _contract_row(representation=unscheduled_representation_observation(125))
    ok, why = validate_row(row)
    assert not ok
    assert "never leave it not_scheduled" in why


def test_a_representation_measured_over_an_empty_sample_is_refused():
    """The third defect of 2026-08-25 in contract form: a field that is
    structurally always empty while the row says it was measured."""
    row = _contract_row()
    row["representation"]["sample_size"] = 0
    ok, why = validate_row(row)
    assert not ok
    assert "positive count" in why


def test_a_row_without_the_analytic_cost_is_refused_at_every_horizon():
    """It comes from the SPEC, so there is no horizon and no failure mode that
    excuses its absence -- including a candidate that never constructed."""
    for horizon in (50, 125, 400, 1_000):
        row = _contract_row(horizon=horizon)
        del row["cost"]["analytic"]["flops_per_token"]
        ok, why = validate_row(row)
        assert not ok, f"N={horizon} accepted a row with no analytic cost"
        assert "flops_per_token" in why


def test_analytic_cost_may_never_be_passed_off_as_a_measurement():
    row = _contract_row()
    row["cost"]["analytic"]["model_is_analytic"] = False
    ok, why = validate_row(row)
    assert not ok
    assert "mistake them for measurements" in why


def test_an_unbuildable_candidate_still_carries_its_analytic_cost():
    """The one cost fact that survives a candidate the generator could not
    build. A row that dropped it would lose the only thing measurable about
    the block, and how often the generator produces such blocks is itself a
    finding this line is here to record."""
    row = _contract_row(
        horizon=50,
        capability=unscheduled_capability_observation(50),
        representation={
            **unmeasurable_representation_observation(
                "the candidate did not construct"
            ),
            # Present and empty. No dock, so no pictures -- but the key exists,
            # because an absent key and an empty schedule are different
            # findings and only one of them means the capture path is broken.
            "captures": [],
        },
        probe=_unbuilt_probe_block(),
        cost=as_cost_block(
            memory_trace=_memory_trace(docked=False),
            analytic=build_cost_model(
                attention_kind="mamba3",
                ffn_kind="swiglu",
                dim=192,
                n_heads=4,
                head_dim=48,
                ffn_hidden_mult=4.0,
                depth=1,
                seq_len=1_024,
                trainable_params=250_000,
            ),
            reason="the candidate did not construct",
        ),
    )
    ok, why = validate_row(row)
    assert ok, why
    assert row["cost"]["analytic"]["kv_growth_class"] == "constant"


def test_the_capability_schedule_has_exactly_one_definition():
    """The scorer reads the contract's schedule rather than restating it, so
    the thing that measures and the thing that refuses cannot drift apart."""
    for horizon in (50, 125, 400, 1_000, 3_000):
        scored = set(sets_for_horizon(horizon))
        required = set(capability_sets_for_horizon(horizon))
        assert scored == required - {CAPABILITY_POOLED_SET}


# --- L4: the per-pair records that were computed and thrown away -----------


def _flat_scorer(values):
    """A scorer returning fixed log-probabilities, good and bad interleaved."""
    return lambda texts: list(values)


def test_every_pair_keeps_the_numbers_that_produced_the_accuracy():
    """L4. Accuracy is one bit per pair; the margin is the evidence.

    Both log-probabilities, the margin and the verdict are computed on the way
    to `accuracy` and were previously discarded at the instant they existed.
    """
    from scale1_line.capability_probe import score_set

    pairs = [
        {"good": "a", "bad": "b"},
        {"good": "c", "bad": "d"},
        {"good": "e", "bad": "f"},
    ]
    # pair 0 right by 0.5, pair 1 wrong by 2.0, pair 2 right by 0.25
    scores = [-1.0, -1.5, -4.0, -2.0, -0.5, -0.75]

    result = score_set(name="makulluk_tr", pairs=pairs, score_texts=_flat_scorer(scores))

    assert result.accuracy == pytest.approx(2 / 3)
    assert len(result.pairs) == 3
    assert [record.correct for record in result.pairs] == [True, False, True]
    assert result.pairs[0].margin == pytest.approx(0.5)
    assert result.pairs[1].margin == pytest.approx(-2.0)
    assert result.pairs[2].margin == pytest.approx(0.25)
    assert result.pairs[0].good_score == pytest.approx(-1.0)
    assert result.pairs[0].bad_score == pytest.approx(-1.5)


def test_a_pair_that_could_not_be_scored_is_not_a_wrong_answer():
    """A dropped pair is a question with no reading, not a question got wrong.

    Counting it as a failure would understate every candidate by the rate at
    which the scorer produced non-finite values -- a rate that is itself a
    property of the candidate.
    """
    from scale1_line.capability_probe import score_set

    pairs = [{"good": "a", "bad": "b"}, {"good": "c", "bad": "d"}]
    scores = [-1.0, -2.0, float("nan"), -1.0]

    result = score_set(name="makulluk_tr", pairs=pairs, score_texts=_flat_scorer(scores))

    assert result.n_scored == 1
    assert result.accuracy == pytest.approx(1.0)
    assert len(result.pairs) == 2, "the dropped pair vanished from the record"
    dropped = result.pairs[1]
    assert dropped.correct is None, "an unscorable pair was recorded as an answer"
    assert dropped.margin is None
    assert dropped.dropped_reason


def test_small_sets_keep_their_pairs_in_the_row_and_large_sets_go_to_the_store():
    """Protocol section 6.2's decision, enforced rather than described.

    The two halves of this family differ by three orders of magnitude, so a
    single rule would be wrong for one of them.
    """
    from scale1_line.capability_probe import PairRecord, SetScore, as_row_block

    def _score(name, n):
        return SetScore(
            name=name,
            n_pairs=n,
            n_scored=n,
            accuracy=0.6,
            chance_baseline=0.5,
            standard_error=0.05,
            delta_vs_base=0.1,
            adequately_powered=n >= 100,
            pairs=tuple(
                PairRecord(
                    index=i, good_score=-1.0, bad_score=-2.0, margin=1.0, correct=True
                )
                for i in range(n)
            ),
        )

    stored: dict[str, int] = {}

    def store(name, records):
        stored[name] = len(records)
        return {"digest": f"{name}-digest", "count": len(records)}

    block = as_row_block(
        [_score("makulluk_tr", 3), _score("blimp", 5)], store_large_pairs=store
    )

    assert len(block["sets"]["makulluk_tr"]["pairs"]) == 3, (
        "a small set's pairs must stay readable in the row"
    )
    assert block["sets"]["blimp"]["pairs"] == [], (
        "a large set inlined thousands of records into the row"
    )
    assert stored == {"blimp": 5}
    assert block["large_set_pairs"]["blimp"]["digest"] == "blimp-digest"


def test_dropping_large_pairs_without_a_store_is_recorded_not_silent():
    """Silently discarding a measurement is the failure this line keeps making."""
    from scale1_line.capability_probe import PairRecord, SetScore, as_row_block
    from scale1_line.row_contract import MeasurementStatus

    score = SetScore(
        name="turblimp",
        n_pairs=2,
        n_scored=2,
        accuracy=0.5,
        chance_baseline=0.5,
        standard_error=0.1,
        delta_vs_base=None,
        adequately_powered=False,
        pairs=(
            PairRecord(index=0, good_score=-1.0, bad_score=-2.0, margin=1.0, correct=True),
            PairRecord(index=1, good_score=-2.0, bad_score=-1.0, margin=-1.0, correct=False),
        ),
    )
    block = as_row_block([score])

    reference = block["large_set_pairs"]["turblimp"]
    assert reference["status"] == MeasurementStatus.NOT_MEASURABLE.value
    assert reference["reason"], "the records were dropped and the row says nothing"


# --- L6: the draw stops being a promise and becomes evidence ---------------


def test_the_starts_come_back_with_the_batch():
    """A seed is a promise about a computation, not a record of data.

    It stops being sufficient the moment the RNG path, the region arithmetic
    or the corpus file changes -- and nothing stored would reveal that it had.
    """
    from scale1_line.probe_region import ProbeRegion

    corpus = _FakeCorpus(tokens=1_000_000, seq_len=256)
    region = ProbeRegion(corpus, token_start=0, token_end=900_000)
    drawn = region.batch(batch_size=8, seed=11)

    assert len(drawn.starts) == 8
    assert drawn.seed == 11
    assert drawn.seq_len == 256
    assert all(isinstance(value, int) for value in drawn.starts)


def test_the_recorded_draw_makes_the_common_random_number_claim_checkable():
    """The point of storing starts: an auditor can VERIFY the two arms matched.

    Before this, "both arms saw the same text" rested entirely on both calls
    having been passed the same seed -- which is exactly the kind of invariant
    that survives in a comment long after it stops being true in the code.
    """
    from scale1_line.probe_region import ProbeRegion

    corpus = _FakeCorpus(tokens=1_000_000, seq_len=256)
    region = ProbeRegion(corpus, token_start=0, token_end=900_000)

    base_arm = region.batch(batch_size=4, seed=7)
    candidate_arm = region.batch(batch_size=4, seed=7)
    different = region.batch(batch_size=4, seed=8)

    assert base_arm.as_row_value()["starts"] == candidate_arm.as_row_value()["starts"]
    assert base_arm.as_row_value()["starts"] != different.as_row_value()["starts"]


def test_the_drawn_batch_still_reads_as_a_pair_of_tensors():
    """Callers that only want the tokens must not have to know about identity."""
    from scale1_line.probe_region import ProbeRegion

    corpus = _FakeCorpus(tokens=1_000_000, seq_len=256)
    region = ProbeRegion(corpus, token_start=0, token_end=900_000)
    inputs, targets = region.batch(batch_size=4, seed=3)
    assert inputs is not None and targets is not None


def test_the_recorded_draw_is_plain_row_data():
    import json

    from scale1_line.probe_region import ProbeRegion

    corpus = _FakeCorpus(tokens=1_000_000, seq_len=256)
    region = ProbeRegion(corpus, token_start=0, token_end=900_000)
    value = region.batch(batch_size=4, seed=3).as_row_value()

    assert json.loads(json.dumps(value)) == value
    assert value["batch_size"] == 4


# --- L5: the schedule is a property of the ROW, not of the code -------------


def test_a_representation_reading_with_no_captures_is_refused():
    """The defect in contract form: three scalars that look like a family,
    and the matrices they were read off nowhere in the row."""
    row = _contract_row()
    del row["representation"]["captures"]
    ok, why = validate_row(row)
    assert not ok
    assert "captures" in why


def test_a_completed_probe_that_skipped_capture_points_is_refused():
    """A capture path that quietly stopped firing must not produce rows that
    validate. This is the whole reason the schedule is checked against the row
    instead of trusted to the writer."""
    row = _contract_row(horizon=125)
    row["representation"]["captures"] = _captures(125)[:3]
    ok, why = validate_row(row)
    assert not ok
    assert "schedule" in why


def test_a_capture_point_off_the_schedule_is_refused():
    """The other direction. A schedule that GREW for one candidate is the same
    outcome-dependent missingness as one that shrank."""
    row = _contract_row(horizon=125)
    captures = _captures(125)
    extra = dict(captures[-1])
    extra["step_index"] = 100
    row["representation"]["captures"] = sorted(
        captures + [extra], key=lambda point: point["step_index"]
    )
    ok, why = validate_row(row)
    assert not ok


def test_a_failed_capture_point_must_say_why_but_does_not_void_the_family():
    """H4 in contract form: eleven good pictures and one failure is eleven
    pictures of data -- provided the failure names its reason."""
    row = _contract_row(horizon=125)
    captures = _captures(125)
    captures[2] = {
        "step_index": captures[2]["step_index"],
        "status": "not_measurable",
        "reason": "",
        "input": None,
        "output": None,
    }
    row["representation"]["captures"] = captures
    ok, why = validate_row(row)
    assert not ok, "a gap with no reason was accepted"
    assert "reason" in why

    captures[2]["reason"] = "the device dropped the sample"
    ok, why = validate_row(row)
    assert ok, why


def test_a_measured_capture_point_without_stored_bytes_is_refused():
    """`measured` with no digest is a point claiming a picture that is not in
    the store -- unrecoverable, and invisible until someone tries to read it."""
    row = _contract_row(horizon=125)
    captures = _captures(125)
    captures[0]["output"] = None
    row["representation"]["captures"] = captures
    ok, why = validate_row(row)
    assert not ok
    assert "stored bytes" in why


def _memory_trace(*, leak=0, docked=True):
    """The section 6.4 four-point trace, as a real probe records it."""
    from scale1_line.cost_model import memory_trace, memory_trace_point

    base = 1_000_000
    if not docked:
        return memory_trace(
            [
                memory_trace_point("before_dock", {"allocated_bytes": base}),
                memory_trace_point("after_dock", None, "the candidate did not construct"),
                memory_trace_point("peak", None, "the candidate did not construct"),
                memory_trace_point("after_restore", {"allocated_bytes": base + leak}),
            ]
        )
    return memory_trace(
        [
            memory_trace_point("before_dock", {"allocated_bytes": base}),
            memory_trace_point("after_dock", {"allocated_bytes": base + 500_000}),
            memory_trace_point("peak", {"allocated_bytes": base + 4_000_000}),
            memory_trace_point("after_restore", {"allocated_bytes": base + leak}),
        ]
    )


def _growth_moment():
    """Section 6.5 on the candidate row. Unobserved-with-reasons, which is the
    honest state of the line while `admission` is unwritten -- and the state
    the contract must accept, since refusing it would block work rather than
    catch a defect."""
    from scale1_line.growth_moment import unobserved_growth_moment

    return unobserved_growth_moment("this fixture records no admission rule")


def _activation_sample():
    """A sample at the PRE-REGISTERED geometry.

    256 rows and not two: the contract checks the geometry now, because
    effective rank over a dim-wide output is capped at the row count and a
    short sample reports a bound as though it were a measurement. A fixture
    that claimed `measured` at 2 rows would be asserting the sample may
    shrink.
    """
    block_input = [[float(i % 7), float(i % 5)] for i in range(256)]
    block_output = [[v * 0.9 + 0.1 for v in row] for row in block_input]
    return block_input, block_output


def _probe_block(horizon, steps=None):
    """A probed row's series, ALL of them, step-aligned.

    The contract checks every step-aligned series against every other and
    against `steps_requested`. A fixture carrying two of them would be a
    fixture asserting the other twenty-one may be absent on a completed
    probe, which is the hollow row the contract exists to refuse.
    """
    from scale1_line.row_contract import STEP_ALIGNED_SERIES

    n = int(horizon) if steps is None else int(steps)
    block = {"probe_status": "completed", "steps_requested": n, "chunk_seal": _chunk_seal(n)}
    for name in STEP_ALIGNED_SERIES:
        if name == "island_layer_grad_rms_series":
            block[name] = [[0.1]] * n
        elif name in ("loss_status_series", "step_abort_reason_series",
                      "grad_observation_reason_series", "lr_source_series"):
            block[name] = [""] * n
        else:
            block[name] = [0.1] * n
    block["loss_status_series"] = ["measured"] * n
    return block


def _unbuilt_probe_block(horizon=50):
    """What a candidate that never constructed leaves behind.

    Present, with every series EMPTY and a status that is not `completed`.
    The block is required at a real horizon -- a row whose probe left no block
    is a row about a probe that left no trace -- but its series are empty
    because there was nothing to record, and the contract's length rule only
    binds a probe that claims to have completed.
    """
    from scale1_line.row_contract import STEP_ALIGNED_SERIES

    block = {
        "probe_status": "construct_failed",
        "steps_requested": int(horizon),
        "chunk_seal": _chunk_seal(0),
    }
    for name in STEP_ALIGNED_SERIES:
        block[name] = []
    return block


def _chunk_seal(steps, chunk_steps=50):
    """The section 6.7 seal, covering the probe contiguously.

    Built from the pre-registered chunk size rather than a single made-up
    chunk: the contract checks that the ranges cover every recorded step with
    no gap, and a one-chunk fixture would not exercise the ordering rule at
    all.
    """
    chunks = []
    start = 0
    while start < steps:
        end = min(start + chunk_steps, steps)
        chunks.append(
            {
                "candidate_id": "cand_0",
                "horizon": steps,
                "crn_seed": 11,
                "chunk_index": len(chunks),
                "step_start": start,
                "step_end": end,
                "digest": f"chunk{len(chunks):026d}",
            }
        )
        start = end
    return {
        "status": "measured",
        "reason": "",
        "chunk_steps": chunk_steps,
        "chunks": chunks,
        "steps_covered": steps,
        "steps_recorded": steps,
    }
