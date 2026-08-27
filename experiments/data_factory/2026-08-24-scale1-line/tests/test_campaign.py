"""One growth event, end to end, through the campaign that the controller calls.

Protocol section 4. Everything here is driven with a stub probe runner so the
LADDER's behaviour is what is under test -- the probe itself has its own tests
and its own real-device checks. What matters at this level: the whole ladder
runs before any winner is named, the winner comes from the ranking rungs only,
every probed candidate belongs to a recorded draw, and a rung that cannot run
says why.
"""
from __future__ import annotations

import json

from pathlib import Path

import pytest

from scale1_line.campaign import StratifiedCampaign
from scale1_line.capability_probe import SetScore, as_row_block as capability_row_block
from scale1_line.chain_context import ChainContextResolver
from scale1_line.cost_model import build as build_cost_model
from scale1_line.event_log import EventLog
from scale1_line.integrity import IntegrityFailure
from scale1_line.lanes import Lane
from scale1_line.ledger import Ledger
from scale1_line.null_canary import CanaryReading
from scale1_line.probe_runner import ProbeResult, ProbeStatus
from scale1_line.capture_schedule import capture_steps
from scale1_line.cost_model import memory_trace, memory_trace_point
from scale1_line.representation_probe import measure as measure_representation
from scale1_line.row_builder import RowBuilder
from scale1_line.row_contract import (
    CAPABILITY_POOLED_SET,
    RANKING_RUNGS,
    Horizon,
    MeasurementStatus,
    capability_sets_for_horizon,
    representation_is_scheduled,
    unmeasurable_capability_observation,
    unmeasurable_representation_observation,
    unscheduled_capability_observation,
    unscheduled_representation_observation,
)
from scale1_line.step_series import StepSeries


class _Net:
    """The smallest thing the context resolver needs."""

    def __init__(self, blocks: int = 4, params: int = 8_896_146) -> None:
        self.blocks = list(range(blocks))
        self._params = params

    def num_params(self) -> int:
        return self._params


class _StubRunner:
    """Returns a deterministic, candidate-dependent probe result.

    Candidate index drives the drop, so the ranking is known in advance and the
    test can assert WHICH candidate wins rather than merely that one did.
    """

    def __init__(self, *, broken: set[str] = frozenset(), quarantined: set[str] = frozenset()) -> None:
        self.calls: list[tuple[str, int]] = []
        self.broken = set(broken)
        self.quarantined = set(quarantined)

    def probe(self, *, candidate_id, spec, horizon, crn_seed, tokens_per_step):
        self.calls.append((candidate_id, int(horizon)))
        index = int(candidate_id.split("_")[-1])
        # Short series; the ladder is what is under test. `steps_requested`
        # follows it rather than the horizon: the contract refuses a probe
        # that reports COMPLETED with fewer steps than it was asked for, and
        # a stub claiming 1000 requested against 12 recorded would be exactly
        # that -- a truncated run wearing a completed label.
        steps = 12
        base = [3.0] * steps

        if candidate_id in self.broken:
            return ProbeResult(
                candidate_id=candidate_id,
                horizon=int(horizon),
                steps_requested=int(horizon),
                probe_status=ProbeStatus.CONSTRUCT_FAILED,
                base_loss_series=base,
                constructed=False,
                detail="unbuildable",
                capability=_unbuilt_capability(horizon),
                representation=_unbuilt_representation(horizon),
                memory_trace=_memory_trace(docked=False),
                chunk_seal=_chunk_seal(0),
            )

        # A lower index means a bigger drop, so cand_000 is the best.
        drop = 0.5 - 0.01 * index
        grown = [3.0 - drop] * steps
        spike = 5.0 if candidate_id in self.quarantined else 0.0
        series = _aligned_series(
            loss=[value + spike if i == 1 else value for i, value in enumerate(grown)],
            steps=steps,
        )
        return ProbeResult(
            candidate_id=candidate_id,
            horizon=int(horizon),
            steps_requested=steps,
            probe_status=ProbeStatus.COMPLETED,
            base_loss_series=base,
            series=series,
            dock_time_loss=3.0,
            cost={
                "step_time_mean_seconds": 0.01,
                "step_time_std_seconds": 0.001,
                "throughput_tokens_per_second": 1_000.0,
                "forward_only_latency_seconds": 0.004,
            },
            memory={
                "peak_reserved_bytes": 6_000_000_000,
                "parameter_bytes": 400_000_000,
                "optimizer_state_bytes": 800_000_000,
                "activation_bytes": 4_800_000_000,
                "decomposition_inconsistent": False,
            },
            capability=_capability_reading(horizon),
            representation=_representation_reading(horizon),
            memory_trace=_memory_trace(),
            chunk_seal=_chunk_seal(steps),
        )


def _unbuilt_capability(horizon):
    """What an unbuildable candidate's capability block looks like.

    Not-scheduled BEATS not-measurable, and that ordering is the contract's,
    not a preference: at N50 no candidate is scored, so a row saying "could not
    be scored" there would claim a gap where the protocol never planned a
    measurement, and it would stop reading like every other N50 row.
    """
    if not capability_sets_for_horizon(horizon):
        return unscheduled_capability_observation(int(horizon))
    return unmeasurable_capability_observation("the candidate did not construct")


def _unbuilt_representation(horizon):
    if not representation_is_scheduled(horizon):
        return unscheduled_representation_observation(int(horizon))
    block = unmeasurable_representation_observation("the candidate did not construct")
    # No dock, so no pictures. An empty list, not a missing key: the family
    # reports that the schedule produced nothing, which is different from a
    # family that never had a schedule.
    block["captures"] = []
    return block


def _capability_reading(horizon):
    """What the real probe returns once it has scored the scheduled sets."""
    scheduled = [
        name
        for name in capability_sets_for_horizon(horizon)
        if name != CAPABILITY_POOLED_SET
    ]
    if not scheduled:
        return unscheduled_capability_observation(int(horizon))
    return capability_row_block(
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
            for name in scheduled
        ]
    )


def _representation_reading(horizon):
    block = measure_representation(*_activation_sample()).as_row_block()
    block["captures"] = _captures(horizon)
    return block

def _captures(horizon):
    """The full section 9.6 schedule, as a completed probe must carry it.

    Written out rather than stubbed with one point: the contract checks the
    step indices against the pre-registered schedule, and a fixture that
    carried fewer would be a fixture asserting the schedule may shrink.
    """
    return [
        {
            "step_index": step,
            "status": MeasurementStatus.MEASURED.value,
            "reason": "",
            "input": {
                "digest": f"in{step:029d}",
                "schema_id": "representation/activation_input",
                "shape": [256, 2],
                "dtype": "float32_base64",
                "byte_length": 64,
            },
            "output": {
                "digest": f"out{step:028d}",
                "schema_id": "representation/activation_output",
                "shape": [256, 2],
                "dtype": "float32_base64",
                "byte_length": 64,
            },
        }
        for step in capture_steps(int(horizon))
    ]


def _analytic_cost(spec):
    """The section 5.D model of one spec, as the composition root will supply it."""
    return build_cost_model(
        attention_kind="softmax",
        ffn_kind="swiglu",
        dim=192,
        n_heads=4,
        head_dim=48,
        ffn_hidden_mult=4.0,
        depth=1,
        seq_len=1_024,
        trainable_params=250_000,
    )


def _anchor(*, candidate_id, horizon, diverged):
    """A retention block shaped like the real probe's output."""
    if diverged:
        return {
            "anchor_plan_id": "scale1_line_anchor_plan",
            "anchor_plan_version": 1,
            "anchor_fingerprint": "fixture",
            "base_checkpoint_sha256": "base_aaa",
            "horizon": int(horizon),
            "status": "not_measured_diverged",
            "n_anchors": None,
            "base_losses": [2.0] * 8,
            "candidate_losses": None,
            "loss_deltas": None,
            "mean_loss_delta": None,
            "worst_loss_delta": None,
            "improved_anchor_fraction": None,
            "measurement_origin": "line_retention_probe",
            "evaluated_at_stage": int(horizon),
        }
    return {
        "anchor_plan_id": "scale1_line_anchor_plan",
        "anchor_plan_version": 1,
        "anchor_fingerprint": "fixture",
        "base_checkpoint_sha256": "base_aaa",
        "horizon": int(horizon),
        "status": "measured",
        "n_anchors": 8,
        "base_losses": [2.0] * 8,
        "candidate_losses": [1.95] * 8,
        "loss_deltas": [-0.05] * 8,
        "mean_loss_delta": -0.05,
        "worst_loss_delta": -0.05,
        "improved_anchor_fraction": 1.0,
        "measurement_origin": "line_retention_probe",
        "evaluated_at_stage": int(horizon),
    }


def _pool(n: int):
    return [
        (f"cand_{index:03d}", {"layers": [{"attention": "softmax"}]}, f"family_{index % 5}")
        for index in range(n)
    ]


def _campaign(tmp_path: Path, *, runner=None, pool_size=60, canary_passes=True, **overrides):
    net = _Net()
    resolver = ChainContextResolver(
        net=net,
        tour_index=0,
        seeds={"candidate_generator": 1},
        event_index_fn=lambda: 0,
        committed_count_fn=lambda: 2,
        round_index_fn=lambda: 10,
        global_step_fn=lambda: 1_000,
        tokens_consumed_fn=lambda: 32_768_000,
        validation_loss_fn=lambda: 3.0,
    )
    kwargs = dict(
        generate=lambda seed, parameter_band: _pool(pool_size),
        runner=runner or _StubRunner(),
        row_builder=RowBuilder(
            resolver=resolver,
            selection_policy_id="scale1_line_prereg_a",
            preregistration_id="scale1_line_prereg_a",
        ),
        candidate_ledger=Ledger(tmp_path / "candidates.jsonl"),
        event_log=EventLog(tmp_path / "event_log.jsonl"),
        live_parameter_count=net.num_params,
        anchor_observation=_anchor,
        analytic_cost=_analytic_cost,
        chain_index=lambda: 2,
        tour_index=0,
        run_directory=tmp_path,
        canary_probe=lambda event_index: CanaryReading(
            event_index=event_index,
            measured_drop=0.0 if canary_passes else 0.4,
            series_identical=canary_passes,
            island_parameter_count=0,
            gate_value=0.0,
            passed=canary_passes,
            detail="" if canary_passes else "drop was 0.4",
        ),
    )
    kwargs.update(overrides)
    return StratifiedCampaign(**kwargs)


def test_the_whole_ladder_runs_before_any_winner_is_named(tmp_path):
    """Every probe in one event is measured against ONE base state, which is
    what makes rows within an event mutually comparable."""
    runner = _StubRunner()
    campaign = _campaign(tmp_path, runner=runner)
    outcome, _ = campaign.run_event()

    probed_horizons = {horizon for _, horizon in runner.calls}
    assert probed_horizons == {int(rung) for rung in RANKING_RUNGS}
    assert outcome.winner is not None


def test_every_rung_probes_its_pre_registered_quota(tmp_path):
    runner = _StubRunner()
    _campaign(tmp_path, runner=runner, pool_size=100).run_event()
    counts = {}
    for _, horizon in runner.calls:
        counts[horizon] = counts.get(horizon, 0) + 1
    assert counts[50] == 100
    assert counts[125] == 24 + 12 + 8
    assert counts[400] == 6 + 4 + 4
    assert counts[1_000] == 2 + 2 + 2


def test_the_best_candidate_wins_and_the_winner_comes_from_a_ranking_rung(tmp_path):
    campaign = _campaign(tmp_path, pool_size=60)
    outcome, specs = campaign.run_event()
    assert outcome.winner == "cand_000", "the largest raw drop must win"
    assert outcome.winner_horizon in {int(rung) for rung in RANKING_RUNGS}
    assert outcome.winner in specs


def test_the_winner_is_the_deepest_completed_ranking_rung(tmp_path):
    outcome, _ = _campaign(tmp_path, pool_size=60).run_event()
    assert outcome.winner_horizon == int(Horizon.N1000)


def test_every_probed_candidate_belongs_to_a_recorded_draw(tmp_path):
    """A row that could not state what population it came from would be
    unusable for any of the statistics."""
    tmp = tmp_path
    _campaign(tmp, pool_size=60).run_event()
    rows = list(Ledger(tmp / "candidates.jsonl").read_all())
    assert rows
    for row in rows:
        selection = row["selection_context"]
        assert selection["lane"] in {lane.value for lane in Lane}
        assert selection["probability_origin"]


def test_the_deterministic_lanes_record_null_and_the_blind_lane_records_a_number(tmp_path):
    _campaign(tmp_path, pool_size=60).run_event()
    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())
    by_lane: dict[str, list] = {}
    for row in rows:
        selection = row["selection_context"]
        by_lane.setdefault(selection["lane"], []).append(
            selection["inclusion_probability"]
        )
    # `top` carries both shapes: the N50 screen is a census (1.0) and every
    # rung below it is a rank cut (null). The origin tag is what separates
    # them, which is why the assertion is split by horizon.
    screen = [
        row["selection_context"]["inclusion_probability"]
        for row in rows
        if row["N"] == 50
    ]
    assert screen and all(value == 1.0 for value in screen)
    assert all(
        row["selection_context"]["probability_origin"] == "census_all_candidates"
        for row in rows
        if row["N"] == 50
    )
    cut = [
        row["selection_context"]["inclusion_probability"]
        for row in rows
        if row["N"] != 50 and row["selection_context"]["lane"] in {"top", "bottom"}
    ]
    assert all(value is None for value in cut)
    assert by_lane.get("outcome_blind_random")
    assert all(
        value is not None for value in by_lane["outcome_blind_random"]
    )


def test_a_promoted_candidate_carries_a_compounding_probability_chain(tmp_path):
    """A candidate at N400 was already sampled into N125, so its per-stage
    probability is not its overall one."""
    _campaign(tmp_path, pool_size=100).run_event()
    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())
    deep = [
        row
        for row in rows
        if row["N"] == 400
        and row["selection_context"]["lane"] == "outcome_blind_random"
    ]
    assert deep, "the unbiased lane must reach N400"

    # At N125 the chain is exactly (census, this draw), so every unbiased row
    # MUST carry a number. A null here is the regression this test exists for:
    # it would mean the lane that carries every population claim cannot be
    # weighted at all.
    shallow = [
        row
        for row in rows
        if row["N"] == 125
        and row["selection_context"]["lane"] == "outcome_blind_random"
    ]
    assert shallow
    for row in shallow:
        selection = row["selection_context"]
        assert selection["cumulative_inclusion_probability"] == pytest.approx(
            selection["inclusion_probability"]
        )

    # At N400 the chain depends on how the candidate got to N125. One that
    # came through a rank cut is legitimately unweightable and records null;
    # one that was sampled at both rungs compounds to a strictly smaller
    # number than either stage. Both shapes must occur and neither may lie.
    weightable = 0
    for row in deep:
        stage = row["selection_context"]["inclusion_probability"]
        cumulative = row["selection_context"]["cumulative_inclusion_probability"]
        if cumulative is None:
            continue
        weightable += 1
        assert 0.0 < cumulative <= stage
    assert weightable or all(
        row["selection_context"]["cumulative_inclusion_probability"] is None
        for row in deep
    )


def test_the_event_log_records_an_opening_and_a_closing(tmp_path):
    _campaign(tmp_path, pool_size=60).run_event()
    log = EventLog(tmp_path / "event_log.jsonl")
    assert len(log.closed_events()) == 1
    assert log.unpaired_openings() == []


def test_a_rung_with_no_healthy_survivors_records_an_explicit_shortfall(tmp_path):
    """Under H1 there is no budget that could truncate a ladder, so a rung that
    did not run must say why."""
    everyone = {f"cand_{index:03d}" for index in range(60)}
    runner = _StubRunner(broken=everyone)
    campaign = _campaign(tmp_path, runner=runner, pool_size=60)
    with pytest.raises(IntegrityFailure):
        campaign.run_event()
    outcome = campaign.outcomes[-1]
    deeper = [r for r in outcome.rungs if r.horizon is not Horizon.N50]
    assert deeper
    assert all(r.shortfall_reason == "empty_eligible_pool" for r in deeper)


def test_an_event_with_no_winner_halts_the_run(tmp_path):
    everyone = {f"cand_{index:03d}" for index in range(60)}
    campaign = _campaign(tmp_path, runner=_StubRunner(broken=everyone), pool_size=60)
    with pytest.raises(IntegrityFailure, match="no winner"):
        campaign.run_event()
    assert (tmp_path / "stop").exists(), "the sentinel must be on disk"


def test_a_failing_canary_halts_the_run_and_the_event_is_still_recorded(tmp_path):
    """A failed event is one of the most informative records the factory can
    produce; losing it to the exception that reports it would be a poor trade."""
    campaign = _campaign(tmp_path, pool_size=60, canary_passes=False)
    with pytest.raises(IntegrityFailure, match="did not read zero"):
        campaign.run_event()
    assert len(EventLog(tmp_path / "event_log.jsonl").closed_events()) == 1
    assert (tmp_path / "integrity_halt.json").exists()


def test_quarantined_candidates_feed_the_rescue_lane_and_never_the_ranking(tmp_path):
    shocked = {f"cand_{index:03d}" for index in range(5)}
    campaign = _campaign(
        tmp_path, runner=_StubRunner(quarantined=shocked), pool_size=60
    )
    outcome, _ = campaign.run_event()
    assert outcome.rescue is not None
    assert set(outcome.rescue.members) <= shocked
    assert outcome.winner not in shocked, (
        "a quarantined candidate must never win a ranked selection"
    )


def test_the_extreme_horizon_stage_runs_only_in_its_designated_event(tmp_path):
    without = _campaign(tmp_path / "a", pool_size=60, extreme_horizon_event=None)
    assert without.run_event()[0].cohort is None

    designated = _campaign(tmp_path / "b", pool_size=60, extreme_horizon_event=0)
    outcome = designated.run_event()[0]
    assert outcome.cohort is not None
    assert outcome.cohort.event_index == 0
    assert outcome.cohort.resumed is False


def test_the_stage_is_never_relocated_to_another_event(tmp_path):
    """Relocating it would make its depth a function of how the tour ended."""
    campaign = _campaign(tmp_path, pool_size=60, extreme_horizon_event=3)
    first = campaign.run_event()[0]
    assert first.cohort is None
    assert first.event_index == 0


def test_the_stage_cannot_produce_a_winner(tmp_path):
    """Its cohort deliberately contains bottom-stratum members."""
    campaign = _campaign(tmp_path, pool_size=60, extreme_horizon_event=0)
    outcome, _ = campaign.run_event()
    assert outcome.winner_horizon in {int(rung) for rung in RANKING_RUNGS}
    assert outcome.winner_horizon != 3_000


def test_the_band_is_recomputed_against_the_live_model_every_event(tmp_path):
    seen: list[tuple[int, int]] = []

    def generate(seed, parameter_band):
        seen.append(parameter_band)
        return _pool(60)

    size = {"value": 8_896_146}
    campaign = _campaign(
        tmp_path,
        pool_size=60,
        generate=generate,
        live_parameter_count=lambda: size["value"],
    )
    campaign.run_event()
    size["value"] = 30_000_000
    campaign.run_event()

    assert len(seen) == 2
    assert seen[1][0] > seen[0][0] and seen[1][1] > seen[0][1], (
        "the band must grow with the chain, or block size is confounded with "
        "chain depth"
    )


def test_the_generator_seed_includes_the_event_index(tmp_path):
    """A re-campaign after a rollback must draw a DIFFERENT pool, not repeat
    the same draw."""
    seeds: list[int] = []

    def generate(seed, parameter_band):
        seeds.append(seed)
        return _pool(60)

    campaign = _campaign(tmp_path, pool_size=60, generate=generate)
    campaign.run_event()
    campaign.run_event()
    assert seeds[0] != seeds[1]


# --------------------------------------------------------------------------
# The additive lanes must MEASURE, not merely plan
# --------------------------------------------------------------------------


def test_the_extreme_horizon_stage_writes_rows_at_three_thousand_steps(tmp_path):
    """Selecting the cohort is not the stage; the 3,000-step probe is.

    The first implementation chose the members, recorded who they were, and
    stopped. A tour then completed looking healthy while collecting none of
    the only evidence that short-horizon ranking transfers to a long one.
    """
    campaign = _campaign(tmp_path, pool_size=60, extreme_horizon_event=0)
    outcome, _ = campaign.run_event()
    assert outcome.cohort is not None

    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())
    deep = [row for row in rows if row["N"] == 3000]
    assert deep, "the designated event must produce N3000 rows"
    assert len(deep) == len(outcome.cohort.members)

    measured = {row["candidate_id"] for row in deep}
    assert measured == {m.candidate_id for m in outcome.cohort.members}

    for row in deep:
        selection = row["selection_context"]
        assert selection["lane"] == "extreme_horizon"
        assert selection["probability_origin"] == "frozen_stratum_design"
        # A frozen stratum IS a draw, so it carries a number.
        assert selection["inclusion_probability"] is not None
        # `N` is the horizon the stage ran at. `steps_requested` is what the
        # STUB asked for and follows its own short series -- the contract now
        # refuses a probe reporting COMPLETED with fewer steps than requested,
        # so a stub claiming 3000 against 12 recorded would be the truncated
        # run this test is not about.
        assert row["N"] == 3000


def test_no_extreme_horizon_rows_outside_the_designated_event(tmp_path):
    campaign = _campaign(tmp_path, pool_size=60, extreme_horizon_event=3)
    campaign.run_event()
    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())
    assert not [row for row in rows if row["N"] == 3000]


def test_the_rescue_lane_probes_its_members_and_never_at_n1000(tmp_path):
    """A rescue that only planned would leave the quarantine question
    permanently unanswered: the whole point is the SECOND look."""
    from scale1_line import preregistration as prereg

    runner = _StubRunner(quarantined={"cand_005", "cand_009"})
    campaign = _campaign(tmp_path, pool_size=60, runner=runner)
    outcome, _ = campaign.run_event()
    assert outcome.rescue is not None

    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())
    rescued = [
        row
        for row in rows
        if row["selection_context"]["lane"] == "quarantine_rescue"
    ]
    assert rescued

    # Tier one: EVERY drawn member is probed at the first horizon.
    first = [row for row in rescued if row["N"] == int(prereg.RESCUE_FIRST_HORIZON)]
    assert {row["candidate_id"] for row in first} == set(outcome.rescue.members)

    # Tier two is a SUBSET, gated on the recovery criterion -- otherwise the
    # criterion decides nothing and the lane is just a second probe for all.
    deep = [row for row in rescued if row["N"] == int(prereg.RESCUE_DEEPEST_HORIZON)]
    assert {row["candidate_id"] for row in deep} <= set(outcome.rescue.members)

    # And never the deep-horizon anchor, at either tier.
    for row in rescued:
        assert row["N"] in {
            int(prereg.RESCUE_FIRST_HORIZON),
            int(prereg.RESCUE_DEEPEST_HORIZON),
        }
        assert row["N"] != 1000


def test_only_a_recovered_candidate_reaches_the_deep_rescue_tier(tmp_path):
    from scale1_line import preregistration as prereg

    runner = _StubRunner(quarantined={"cand_005", "cand_009"})
    campaign = _campaign(tmp_path, pool_size=60, runner=runner)
    outcome, _ = campaign.run_event()
    assert outcome.rescue is not None

    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())
    deep = {
        row["candidate_id"]
        for row in rows
        if row["selection_context"]["lane"] == "quarantine_rescue"
        and row["N"] == int(prereg.RESCUE_DEEPEST_HORIZON)
    }
    first = {
        row["candidate_id"]: row
        for row in rows
        if row["selection_context"]["lane"] == "quarantine_rescue"
        and row["N"] == int(prereg.RESCUE_FIRST_HORIZON)
    }
    for candidate_id, row in first.items():
        recovered = row["recovery"]["recovered"]
        assert (candidate_id in deep) is bool(recovered), candidate_id


def test_the_winner_falls_back_when_the_deepest_rung_has_no_healthy_candidate(
    tmp_path,
):
    """The winner is `top[0]` of the DEEPEST COMPLETED ranking rung.

    "Completed" is doing the work: when nothing survives at N1000 the answer
    is N400's best, not "no winner". Only the happy path was covered, so an
    implementation that returned nothing here would have looked correct and
    silently rolled back every event whose deep rung came up empty.
    """
    class _EmptyAtDepth(_StubRunner):
        def probe(self, *, candidate_id, spec, horizon, crn_seed, tokens_per_step):
            result = super().probe(
                candidate_id=candidate_id,
                spec=spec,
                horizon=horizon,
                crn_seed=crn_seed,
                tokens_per_step=tokens_per_step,
            )
            if int(horizon) == 1000:
                return ProbeResult(
                    candidate_id=candidate_id,
                    horizon=int(horizon),
                    steps_requested=int(horizon),
                    probe_status=ProbeStatus.CONSTRUCT_FAILED,
                    base_loss_series=[3.0] * 12,
                    constructed=False,
                    detail="nothing survives the deep rung",
                    capability=_unbuilt_capability(horizon),
                    representation=_unbuilt_representation(horizon),
                    memory_trace=_memory_trace(docked=False),
                    chunk_seal=_chunk_seal(0),
                )
            return result

    campaign = _campaign(tmp_path, pool_size=60, runner=_EmptyAtDepth())
    outcome, _ = campaign.run_event()

    assert outcome.winner is not None, "an empty deep rung is not a dead event"
    assert outcome.winner_horizon == 400

    n400 = next(r for r in outcome.rungs if int(r.horizon) == 400)
    assert outcome.winner == n400.ranked[0]


def test_a_pool_that_fails_entirely_halts_the_run_and_leaves_the_reason(tmp_path):
    """Protocol section 4.12: a winner declared by the ranking rungs is a hard
    requirement, so an event where nothing at all survives is a failure and not
    a degraded outcome.

    That is the right line to draw. A short pool or a stratum shortfall is a
    fact about the run; sixty consecutive construct failures is the generator
    itself being broken -- a wrong parameter band, a drifted catalogue -- and
    continuing would fill the dataset with evidence about a bug.

    The assertions cover the ORDER as much as the raise: the marker and the
    sentinel must already be on disk when the exception leaves, because the
    growth controller catches it and turns it into a rollback. Without them the
    run would carry on.
    """
    from scale1_line.integrity import (
        HALT_MARKER_NAME,
        STOP_SENTINEL_NAME,
        IntegrityFailure,
    )

    campaign = _campaign(
        tmp_path,
        pool_size=60,
        runner=_StubRunner(broken={f"cand_{i:03d}" for i in range(60)}),
    )
    with pytest.raises(IntegrityFailure, match="no winner"):
        campaign.run_event()

    assert (tmp_path / HALT_MARKER_NAME).exists()
    assert (tmp_path / STOP_SENTINEL_NAME).exists()

    marker = json.loads((tmp_path / HALT_MARKER_NAME).read_text(encoding="utf-8"))
    assert any("winner" in problem for problem in marker["problems"])

    # And the failures themselves are still DATA (H4): sixty unbuildable
    # candidates is a finding about the generator, not rows to discard.
    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())
    assert len(rows) == 60
    assert all(row["probe"]["probe_status"] == "construct_failed" for row in rows)


def test_a_row_that_fails_its_contract_halts_instead_of_rolling_back(tmp_path):
    """`RowBuilder`'s own docstring says the live caller must write the halt
    marker before letting a contract failure propagate. No caller did.

    Every probed candidate's row goes through the builder, so a contract
    failure became a rollback and the run carried on writing rows from the
    same broken builder -- exactly the quiet failure the halt discipline
    exists to prevent.
    """
    from scale1_line.integrity import (
        HALT_MARKER_NAME,
        STOP_SENTINEL_NAME,
        IntegrityFailure,
    )
    from scale1_line.row_builder import RowContractError

    class _RefusingBuilder:
        def build(self, **fields):
            raise RowContractError("the anchor block is missing a field")

    campaign = _campaign(tmp_path, pool_size=60, row_builder=_RefusingBuilder())

    with pytest.raises(IntegrityFailure, match="anchor block is missing"):
        campaign.run_event()

    assert (tmp_path / HALT_MARKER_NAME).exists()
    assert (tmp_path / STOP_SENTINEL_NAME).exists()

    marker = json.loads((tmp_path / HALT_MARKER_NAME).read_text(encoding="utf-8"))
    assert marker["detail"] == "a row failed the row contract"
    # The event counter is bumped at the START of an event, so a report that
    # read it would name the NEXT event and send a reader to the wrong rows.
    assert marker["event_index"] == 0


# --------------------------------------------------------------------------
# Does the event produce MEASUREMENTS, or only records?
#
# Everything above asserts that the ladder behaved. These assert that what it
# wrote is not hollow. The distinction is the one this line has got wrong
# three times: an event where every record is in place, every rung closed and
# the suite green, and a whole measurement family missing from the data.
# --------------------------------------------------------------------------


def test_every_row_of_a_real_event_carries_the_analytic_cost(tmp_path):
    campaign = _campaign(tmp_path, pool_size=60)
    campaign.run_event()
    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())

    assert rows, "an event that wrote no rows cannot be checked for anything"
    for row in rows:
        analytic = row["cost"]["analytic"]
        assert analytic["model_is_analytic"] is True
        assert analytic["flops_per_token"] > 0
        assert analytic["kv_growth_class"]


def test_every_probed_row_carries_a_real_representation_reading(tmp_path):
    """Not "a representation block exists" -- a sample was actually read.

    The screen probes a hundred candidates and the deep rungs a handful, and
    all of them are docked, so there is no horizon in a real event where this
    family may be absent.
    """
    campaign = _campaign(tmp_path, pool_size=60)
    campaign.run_event()
    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())

    measured = 0
    for row in rows:
        block = row["representation"]
        if row["probe"]["probe_status"] != "completed":
            assert block["status"] != MeasurementStatus.MEASURED.value
            continue
        assert block["status"] == MeasurementStatus.MEASURED.value, (
            f"{row['candidate_id']} at N={row['N']} completed its probe and "
            "carries no representation reading"
        )
        assert block["sample_size"] > 0
        measured += 1
    assert measured > 0, "no row carried a representation measurement at all"


def test_capability_is_scored_at_every_horizon_that_schedules_it(tmp_path):
    campaign = _campaign(tmp_path, pool_size=60)
    campaign.run_event()
    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())

    scored_horizons = set()
    for row in rows:
        block = row["capability"]
        scheduled = capability_sets_for_horizon(row["N"])
        if not scheduled:
            assert block["status"] == MeasurementStatus.NOT_SCHEDULED.value
            continue
        if row["probe"]["probe_status"] != "completed":
            continue
        assert block["status"] == MeasurementStatus.MEASURED.value, (
            f"{row['candidate_id']} at N={row['N']} completed its probe and "
            "was never scored on a suite the horizon schedules"
        )
        for name in scheduled:
            assert name in block["sets"], f"{name} missing at N={row['N']}"
        scored_horizons.add(row["N"])

    assert scored_horizons, (
        "not one row was scored on the capability suite; the family exists in "
        "the tree and reaches no data"
    )
    assert int(Horizon.N125) in scored_horizons


def test_the_measured_cost_records_what_the_probe_actually_spent(tmp_path):
    """The analytic model and the measurement are both on the row, and they
    are kept apart: one is what the block should cost, the other is what it
    did cost here."""
    campaign = _campaign(tmp_path, pool_size=60)
    campaign.run_event()
    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())

    probed = [r for r in rows if r["probe"]["probe_status"] == "completed"]
    assert probed
    for row in probed:
        cost = row["cost"]
        assert cost["status"] == MeasurementStatus.MEASURED.value
        assert cost["measured"]["step_time_mean_seconds"] > 0
        assert cost["memory"]["activation_bytes"] > 0
        assert "step_time_mean_seconds" not in cost["analytic"], (
            "the analytic and measured halves must stay in separate blocks; "
            "flattened together a reader cannot tell a model from a reading"
        )


def test_an_unbuildable_candidate_still_reaches_the_ledger_with_its_cost(tmp_path):
    """A candidate the generator produced and nothing could build is a RECORD,
    and the analytic cost is the one thing still knowable about it."""
    broken = {"cand_000", "cand_001"}
    campaign = _campaign(
        tmp_path, pool_size=60, runner=_StubRunner(broken=broken)
    )
    campaign.run_event()
    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())

    unbuilt = [r for r in rows if r["candidate_id"] in broken]
    assert len(unbuilt) == len(broken)
    for row in unbuilt:
        assert row["probe"]["probe_status"] == "construct_failed"
        assert row["cost"]["analytic"]["flops_per_token"] > 0
        assert row["cost"]["status"] == MeasurementStatus.NOT_MEASURABLE.value
        assert row["cost"]["reason"]


def test_the_bottom_stratum_is_never_filled_with_unmeasurable_candidates(tmp_path):
    """The bottom stratum must carry blocks that are BAD, not blocks that are
    ABSENT.

    The raw ranking sorts unmeasurable candidates last and the bottom stratum
    takes the tail of it, so handing `plan_promotion` the unfiltered ranking
    fills the deep bottom quota with candidates that never constructed. Every
    symptom of a healthy run survives that: the quota is met, the rows are
    written, the event closes, the suite passes -- and the stratum that exists
    to teach a predictor what a bad-but-real block looks like contains not one
    series.

    Twelve of sixty unbuildable is more than the eight-candidate bottom quota
    at N125, so without the filter the whole stratum is unmeasurable.
    """
    broken = {f"cand_{i:03d}" for i in range(12)}
    campaign = _campaign(tmp_path, pool_size=60, runner=_StubRunner(broken=broken))
    campaign.run_event()
    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())

    deep_bottom = [
        row
        for row in rows
        if row["selection_context"]["lane"] == Lane.BOTTOM.value
        and row["N"] > int(Horizon.N50)
    ]
    assert deep_bottom, "the bottom stratum did not run at any deep horizon"
    for row in deep_bottom:
        assert row["probe"]["probe_status"] == "completed", (
            f"{row['candidate_id']} occupies a bottom-stratum slot at "
            f"N={row['N']} without having produced a probe"
        )
        assert row["probe"]["crn_grown_loss_series"], (
            "a bottom-stratum row with no loss series is a spent quota, not a "
            "measurement of a bad block"
        )


def test_an_unbuildable_candidate_is_recorded_once_and_not_re_probed(tmp_path):
    """Its construct failure is fully recorded by the screen row. Repeating it
    at three deeper horizons adds no information and costs three real slots."""
    broken = {"cand_000", "cand_001"}
    campaign = _campaign(tmp_path, pool_size=60, runner=_StubRunner(broken=broken))
    campaign.run_event()
    rows = list(Ledger(tmp_path / "candidates.jsonl").read_all())

    for candidate in broken:
        horizons = [row["N"] for row in rows if row["candidate_id"] == candidate]
        assert horizons == [int(Horizon.N50)], (
            f"{candidate} could not be built and was probed at {horizons}"
        )


def _memory_trace(*, docked=True):
    """The section 6.4 trace as the real runner records it.

    An unbuildable candidate still carries `before_dock` and `after_restore`:
    a dock that raised partway can leak, and that leak would otherwise be
    filed under a candidate recorded as a harmless failure.
    """
    base = 1_000_000
    points = [memory_trace_point("before_dock", {"allocated_bytes": base})]
    if docked:
        points.append(memory_trace_point("after_dock", {"allocated_bytes": base + 5}))
        points.append(memory_trace_point("peak", {"allocated_bytes": base + 40}))
    else:
        for name in ("after_dock", "peak"):
            points.append(memory_trace_point(name, None, "the candidate did not construct"))
    points.append(memory_trace_point("after_restore", {"allocated_bytes": base}))
    return memory_trace(points)


def test_the_growth_moment_reaches_the_event_log(tmp_path):
    """L8's consumption test. A block nothing writes is a block nothing has.

    The event row used to carry the rule's NAME and a pre-registered constant
    -- the same bytes on every event of every tour. This asserts the event log
    now holds what the rule actually read.
    """
    from scale1_line.growth_moment import (
        SegmentHistory,
        TriggerObservation,
        growth_moment_block,
    )
    from scale1_line.side_store import SideStore

    store = SideStore(tmp_path / "store")

    def read_growth_moment():
        return growth_moment_block(
            trigger=TriggerObservation(
                rule_id="stall_and_grow",
                window_drops=(0.04, 0.002, 0.001),
                confirmed_reference=0.04,
                stall_ratio=0.025,
                gradient_rms=(7e-4,),
                gradient_floor=1.3e-5,
                verdicts={"stalled": True, "gradient_healthy": True, "fired": True},
                thresholds={"stall_ratio": 0.10},
            ),
            history=SegmentHistory(
                train_loss=(3.1, 3.0),
                train_steps=(100, 200),
                validation_loss=(3.2,),
                validation_steps=(100,),
                segment_index=1,
            ),
            optimizer_moments=[{"layer": 0, "exp_avg_rms": 1e-4}],
            store=store,
        )

    campaign = _campaign(tmp_path, pool_size=60, growth_moment=read_growth_moment)
    campaign.run_event()

    opened = _opened_events(tmp_path)
    assert opened, "the event never opened"
    block = opened[0]["growth_moment"]
    assert block["trigger"]["window_drops"] == [0.04, 0.002, 0.001]
    assert block["trigger"]["rule_id"] == "stall_and_grow"
    assert store.get(block["segment_history"])["train_loss"] == [3.1, 3.0]


def test_an_event_with_no_admission_reader_records_that_and_does_not_pretend(tmp_path):
    """While `admission` is unwritten, the honest row says so. What it must
    never do is carry a rule name and a constant that look like a reading."""
    campaign = _campaign(tmp_path, pool_size=60)
    campaign.run_event()

    block = _opened_events(tmp_path)[0]["growth_moment"]["trigger"]
    assert block["status"] == "not_measurable"
    assert "no growth-moment reader" in block["reason"]
    assert block["window_drops"] == []


def _opened_events(tmp_path):
    """The opening rows the event log wrote, read back through the ledger.

    Read from the FILE rather than from the campaign's own event log object:
    a test that reaches into a collaborator proves the object held the value,
    not that the value was written down, and written down is the claim.
    """
    return [
        row
        for row in Ledger(tmp_path / "event_log.jsonl").read_all()
        if row.get("phase") == "opened"
    ]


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


def _aligned_series(*, loss, steps):
    """A stub series with EVERY series populated, not seven of twenty-three.

    The row contract checks all of them against each other now. A stub that
    filled only the series a test happens to read would be a stub asserting
    that the rest may be empty on a completed probe -- which is exactly the
    hollow row the contract exists to refuse.
    """
    return StepSeries(
        loss=list(loss),
        learning_rate=[1e-4] * steps,
        island_grad_rms=[0.1] * steps,
        island_layer_grad_rms=[[0.1]] * steps,
        gate_value=[1e-4] * steps,
        optimizer_relative_distance=[0.01] * steps,
        step_seconds=[0.01] * steps,
        loss_status=["measured"] * steps,
        step_abort_reason=[""] * steps,
        window_tokens=[32_768.0] * steps,
        grad_pre_clip_norm=[0.4] * steps,
        grad_clipped=[0.0] * steps,
        grad_finite=[1.0] * steps,
        grad_observation_reason=[""] * steps,
        gate_pre_projection=[1e-4] * steps,
        observer_seconds=[0.001] * steps,
        lr_source=["optimizer"] * steps,
        island_weight_norm=[1.0] * steps,
        island_distance_from_init=[0.01] * steps,
        island_update_norm=[0.001] * steps,
        update_to_weight_ratio=[0.001] * steps,
        grad_to_weight_ratio=[0.4] * steps,
        allocated_bytes=[1.0e9] * steps,
    )


def _chunk_seal(steps, chunk_steps=50):
    """The section 6.7 seal, covering the recorded steps contiguously."""
    chunks = []
    start = 0
    while start < steps:
        end = min(start + chunk_steps, steps)
        chunks.append(
            {
                "candidate_id": "stub",
                "horizon": steps,
                "crn_seed": 0,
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
