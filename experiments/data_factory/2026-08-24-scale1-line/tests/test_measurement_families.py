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
from scale1_line.representation_probe import (
    effective_rank,
    input_output_cosine,
    measure,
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
from scale1_line.probe_region import ProbeRegion
from scale1_line.row_contract import AnchorStatus, Horizon, validate_row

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
        starts, _ = region.batch(batch_size=16, seed=seed)
        assert starts.min() >= 500_000
        # A window starting here reads seq_len + 1 tokens; none may pass the end.
        assert starts.max() + 256 + 1 <= 600_000


def test_the_same_seed_returns_byte_identical_windows():
    """The base arm and the candidate arm must see the SAME text, or the drop
    measures the text rather than the block."""
    corpus = _FakeCorpus(tokens=1_000_000, seq_len=256)
    region = ProbeRegion(corpus, token_start=0, token_end=900_000)
    first, _ = region.batch(batch_size=8, seed=11)
    again, _ = region.batch(batch_size=8, seed=11)
    other, _ = region.batch(batch_size=8, seed=12)
    assert list(first) == list(again)
    assert list(first) != list(other)


def test_the_region_is_the_same_for_every_event():
    corpus = _FakeCorpus(tokens=1_000_000, seq_len=256)
    region = ProbeRegion(corpus, token_start=100_000, token_end=200_000)
    bounds = region.bounds.as_dict()
    for seed in range(20):
        starts, _ = region.batch(batch_size=4, seed=seed)
        assert starts.min() >= bounds["first_window_start"]
        assert starts.max() <= bounds["last_window_start"]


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
        "row_contract_id": "scale1_line_row_v1",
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
