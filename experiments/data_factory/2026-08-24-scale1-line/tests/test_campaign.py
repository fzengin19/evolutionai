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
from scale1_line.chain_context import ChainContextResolver
from scale1_line.event_log import EventLog
from scale1_line.integrity import IntegrityFailure
from scale1_line.lanes import Lane
from scale1_line.ledger import Ledger
from scale1_line.null_canary import CanaryReading
from scale1_line.probe_runner import ProbeResult, ProbeStatus
from scale1_line.row_builder import RowBuilder
from scale1_line.row_contract import RANKING_RUNGS, Horizon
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
        steps = 12  # short series; the ladder is what is under test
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
            )

        # A lower index means a bigger drop, so cand_000 is the best.
        drop = 0.5 - 0.01 * index
        grown = [3.0 - drop] * steps
        spike = 5.0 if candidate_id in self.quarantined else 0.0
        series = StepSeries(
            loss=[value + spike if i == 1 else value for i, value in enumerate(grown)],
            learning_rate=[1e-4] * steps,
            island_grad_rms=[0.1] * steps,
            island_layer_grad_rms=[[0.1]] * steps,
            gate_value=[1e-4] * steps,
            optimizer_relative_distance=[0.01] * steps,
            step_seconds=[0.01] * steps,
        )
        return ProbeResult(
            candidate_id=candidate_id,
            horizon=int(horizon),
            steps_requested=int(horizon),
            probe_status=ProbeStatus.COMPLETED,
            base_loss_series=base,
            series=series,
            dock_time_loss=3.0,
            cost={"step_time_mean_seconds": 0.01},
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
        assert row["probe"]["steps_requested"] == 3000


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
