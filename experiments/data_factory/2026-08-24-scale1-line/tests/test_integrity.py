"""Fail-loud validation, and the halt order that makes it actually stop the run.

Protocol section 4.12. The load-bearing test here is the ordering one: a bare
raise inside the recipe would be caught by the growth controller and downgraded
to "that event rolled back", so the marker and the sentinel must be on disk
BEFORE the exception leaves.
"""
from __future__ import annotations

import pathlib
import tempfile

import json

import pytest

from scale1_line.capture_schedule import capture_steps
from scale1_line.integrity import (
    HALT_MARKER_NAME,
    STOP_SENTINEL_NAME,
    IntegrityFailure,
    check_attempts,
    enforce,
    halt,
    validate_event,
)
from scale1_line.row_contract import (
    CAPABILITY_POOLED_SET,
    RANKING_RUNGS,
    capability_sets_for_horizon,
    unscheduled_capability_observation,
)


def _row(*, candidate_id="cand_0", lane="top", probability=None, horizon=50, **extra):
    row = {
        "dataset_schema_version": 7,
        "row_contract_id": "scale1_line_row_v2",
        "candidate_id": candidate_id,
        "N": horizon,
        "candidate_genome": {"architecture_hash": "h", "layers": [{}]},
        "base_context": {"tour_index": 0, "chain_index": 1, "event_index": 2},
        "selection_context": {
            "source": lane,
            "selection_policy_id": "p",
            "selection_reason": lane,
            "lane": lane,
            "selected_for_horizon": horizon,
            "candidate_pool_size": 100,
            "eligible_pool_size": 100,
            "source_quota": 24,
            "inclusion_probability": probability,
            "cumulative_inclusion_probability": probability,
            "probability_origin": (
                "quota_over_eligible_pool"
                if lane == "outcome_blind_random"
                else "deterministic_rank_selection"
            ),
            "stratum_shortfall": 0,
            "diversity_signature": None,
            "attempt_index": 0,
            "predictor_eligible": False,
            "decision_input_horizon": None,
            "decision_id": None,
        },
        "observation_context": {"stage_value": horizon},
        "anchor_observation": {
            "anchor_plan_id": "p",
            "anchor_plan_version": 1,
            "anchor_fingerprint": "f",
            "base_checkpoint_sha256": "s",
            "horizon": horizon,
            "status": "measured",
            "n_anchors": 1,
            "base_losses": [2.0],
            "candidate_losses": [1.9],
            "loss_deltas": [-0.1],
            "mean_loss_delta": -0.1,
            "worst_loss_delta": -0.1,
            "improved_anchor_fraction": 1.0,
            "measurement_origin": "line_retention_probe",
            "evaluated_at_stage": horizon,
        },
        "hard_broken": False,
        "quarantined": False,
        "objective_broken": False,
        "broken": {"loss_spike": False},
        "recovery": {"criterion_id": "joint_recovery_1", "recovered": False},
        "probe": _probe_block(horizon),
        "cost": _cost_block(),
        "growth_moment": _opening_row()["growth_moment"],
        "capability": _capability_block(horizon),
        "representation": _representation_block(horizon),
    }
    row.update(extra)
    return row


def _cost_block():
    """Section 5.D as a measured row carries it: the model AND the readings."""
    return {
        "status": "measured",
        "reason": "",
        "analytic": {
            "flops_per_token": 1.0e6,
            "attention_flops_per_token": 6.0e5,
            "ffn_flops_per_token": 4.0e5,
            "state_bytes_per_token": 768,
            "kv_growth_class": "linear_in_context",
            "parameter_bytes": 500_000,
            "model_is_analytic": True,
        },
        "memory_trace": _memory_trace(),
        "measured": {
            "step_time_mean_seconds": 0.01,
            "step_time_std_seconds": 0.001,
            "throughput_tokens_per_second": 1_000.0,
            "forward_only_latency_seconds": 0.004,
        },
        "memory": {
            "peak_reserved_bytes": 6_000_000_000,
            "parameter_bytes": 400_000_000,
            "optimizer_state_bytes": 800_000_000,
            "activation_bytes": 4_800_000_000,
            "decomposition_inconsistent": False,
        },
    }


def _capability_block(horizon):
    scheduled = capability_sets_for_horizon(horizon)
    if not scheduled:
        return unscheduled_capability_observation(int(horizon))
    return {
        "status": "measured",
        "reason": "",
        "sets": {
            name: {
                "name": name,
                "n_pairs": 24,
                "n_scored": 24,
                "accuracy": 0.6,
                "chance_baseline": 0.5,
                "standard_error": 0.1,
                "delta_vs_base": 0.02,
                "adequately_powered": False,
            }
            for name in scheduled
        },
        "primary_turkish_signal": CAPABILITY_POOLED_SET,
        "diagnostic_only": [],
        "absolute_accuracy_may_be_contaminated": True,
    }


def _representation_block(horizon):
    return {
        "status": "measured",
        "reason": "",
        "input_output_cosine": 0.98,
        "relative_residual_norm": 0.14,
        "effective_rank": 1.9,
        "output_dimension": 2,
        "sample_size": 256,
        "captures": _captures(horizon),
    }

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


def _event(**overrides):
    event = {"winner": "cand_0", "winner_horizon": 1_000, "commit_outcome": "committed"}
    event.update(overrides)
    return event


def _clean_kwargs(**overrides):
    kwargs = dict(
        candidate_rows=[_row()],
        event_row=_event(),
        opening_row=_opening_row(),
        executed_rungs={int(rung): 5 for rung in RANKING_RUNGS},
        canary={"passed": True},
    )
    kwargs.update(overrides)
    return kwargs


def test_a_clean_event_passes():
    report = validate_event(**_clean_kwargs())
    assert report.ok, report.problems


def test_an_event_that_probed_nothing_is_a_problem():
    report = validate_event(**_clean_kwargs(candidate_rows=[]))
    assert not report.ok
    assert any("no candidate was probed" in p for p in report.problems)


def test_a_preset_rotation_fallback_is_caught_independently():
    """Two independent checks for one failure, because a silent rotation
    fallback is a defect this project has already been bitten by."""
    report = validate_event(**_clean_kwargs(used_preset_rotation=True))
    assert not report.ok
    assert any("preset-rotation" in p for p in report.problems)


def test_a_missing_winner_is_a_problem():
    report = validate_event(**_clean_kwargs(event_row=_event(winner=None)))
    assert not report.ok
    assert any("no winner" in p for p in report.problems)


def test_a_winner_from_outside_the_ranking_rungs_is_refused():
    """The extreme-horizon stage contains bottom-stratum members by design;
    letting it produce a winner would let a candidate chosen FOR being bad
    win the event."""
    report = validate_event(**_clean_kwargs(event_row=_event(winner_horizon=3_000)))
    assert not report.ok
    assert any("not a ranking rung" in p for p in report.problems)


def test_a_rung_that_vanished_without_a_reason_is_a_bug():
    """Under H1 there is no budget that could have truncated a ladder."""
    executed = {int(rung): 5 for rung in RANKING_RUNGS}
    executed[400] = 0
    report = validate_event(**_clean_kwargs(executed_rungs=executed))
    assert not report.ok
    assert any("N=400 was planned but neither executed" in p for p in report.problems)


def test_an_empty_eligible_pool_is_the_only_legitimate_reason_and_is_flagged():
    executed = {int(rung): 5 for rung in RANKING_RUNGS}
    executed[1_000] = 0
    report = validate_event(
        **_clean_kwargs(
            executed_rungs=executed,
            rung_shortfalls={1_000: "empty_eligible_pool"},
        )
    )
    assert report.ok, report.problems
    assert report.flags["rung_1000_empty_eligible_pool"] is True


def test_any_other_reason_for_a_missing_rung_is_refused():
    executed = {int(rung): 5 for rung in RANKING_RUNGS}
    executed[1_000] = 0
    report = validate_event(
        **_clean_kwargs(
            executed_rungs=executed, rung_shortfalls={1_000: "ran_out_of_time"}
        )
    )
    assert not report.ok
    assert any("only legitimate reason" in p for p in report.problems)


def test_a_canary_that_did_not_read_zero_stops_the_event():
    report = validate_event(
        **_clean_kwargs(canary={"passed": False, "detail": "drop was 0.4"})
    )
    assert not report.ok
    assert any("did not read zero" in p for p in report.problems)


def test_a_missing_canary_is_a_problem():
    report = validate_event(**_clean_kwargs(canary=None))
    assert not report.ok
    assert any("canary did not run" in p for p in report.problems)


def test_a_deterministic_lane_claiming_certainty_is_caught():
    report = validate_event(
        **_clean_kwargs(candidate_rows=[_row(lane="top", probability=1.0)])
    )
    assert not report.ok
    assert any("must be null" in p for p in report.problems)


def test_a_sampled_lane_carrying_a_probability_is_accepted():
    report = validate_event(
        **_clean_kwargs(
            candidate_rows=[_row(lane="outcome_blind_random", probability=0.12)]
        )
    )
    assert report.ok, report.problems


def test_a_degraded_condition_is_flagged_and_the_run_continues():
    """A fact about the run is data; an inconsistency in the record is a bug."""
    row = _row()
    row["selection_context"]["stratum_shortfall"] = 3
    report = validate_event(**_clean_kwargs(candidate_rows=[row]))
    assert report.ok, report.problems
    assert report.flags["stratum_shortfall"] is True


def test_a_candidate_that_did_not_advance_must_say_why():
    """Protocol H4: nothing is silently dropped."""
    report = validate_event(**_clean_kwargs(candidate_rows=[_row(advanced=False)]))
    assert not report.ok
    assert any("no attrition or displacement reason" in p for p in report.problems)

    with_reason = validate_event(
        **_clean_kwargs(
            candidate_rows=[
                _row(advanced=False, attrition_reason="diversity_cap_displaced")
            ]
        )
    )
    assert with_reason.ok, with_reason.problems


# --------------------------------------------------------------------------
# Attempt consistency
# --------------------------------------------------------------------------


def _keyed(candidate_id: str, attempt: int, horizon: int = 50) -> dict:
    return {
        "candidate_id": candidate_id,
        "N": horizon,
        "base_context": {"tour_index": 0, "chain_index": 1, "event_index": 2},
        "selection_context": {"attempt_index": attempt},
    }


def test_a_multi_attempt_cell_is_reported_not_deduplicated():
    report = check_attempts([_keyed("a", 0), _keyed("a", 1), _keyed("b", 0)])
    assert report.ok, report.problems
    assert report.flags["multi_attempt_cells"] == 1


def test_two_measurements_claiming_the_same_attempt_are_a_problem():
    report = check_attempts([_keyed("a", 0), _keyed("a", 0)])
    assert not report.ok
    assert any("same attempt" in p for p in report.problems)


def test_gapped_attempt_indices_are_a_problem():
    report = check_attempts([_keyed("a", 0), _keyed("a", 3)])
    assert not report.ok
    assert any("consecutive from zero" in p for p in report.problems)


def test_an_unkeyable_row_is_reported():
    report = check_attempts([{"candidate_id": "a", "N": 50}])
    assert not report.ok
    assert any("unkeyable" in p for p in report.problems)


# --------------------------------------------------------------------------
# The halt order
# --------------------------------------------------------------------------


def test_the_marker_and_the_sentinel_land_before_the_exception(tmp_path):
    """The load-bearing ordering. The controller catches whatever this raises
    and converts it into a rollback, so the marker and the sentinel are what
    actually stop the run."""
    report = validate_event(**_clean_kwargs(event_row=_event(winner=None)))
    with pytest.raises(IntegrityFailure) as caught:
        halt(run_directory=tmp_path, report=report, event_index=7, detail="no winner")

    marker = tmp_path / HALT_MARKER_NAME
    sentinel = tmp_path / STOP_SENTINEL_NAME
    assert marker.exists(), "the halt marker must be on disk before the raise"
    assert sentinel.exists(), "the stop sentinel must be touched before the raise"

    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload["event_index"] == 7
    assert payload["ok"] is False
    assert payload["problems"]
    assert "next round boundary" in str(caught.value)


def test_a_caught_exception_still_leaves_the_run_stopped(tmp_path):
    """Simulates the controller's own behaviour: it swallows the exception and
    records a rollback. The run must still be stopped afterwards."""
    report = validate_event(**_clean_kwargs(canary={"passed": False}))
    try:
        halt(run_directory=tmp_path, report=report, event_index=1)
    except IntegrityFailure:
        pass  # exactly what the growth controller does
    assert (tmp_path / STOP_SENTINEL_NAME).exists(), (
        "the controller swallowed the exception and the run would have "
        "continued past a broken instrument"
    )


def test_enforce_is_a_no_op_on_a_clean_report(tmp_path):
    report = validate_event(**_clean_kwargs())
    assert enforce(run_directory=tmp_path, report=report, event_index=0) is report
    assert not (tmp_path / HALT_MARKER_NAME).exists()
    assert not (tmp_path / STOP_SENTINEL_NAME).exists()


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


def _opening_row(**overrides):
    """The event's opening row, carrying the section 6.5 growth moment.

    Measured by default. While `admission` is unwritten the real line writes
    an honest `not_measurable` here; the fixture models the state the line is
    being built toward, so the checks that must hold THEN are exercised NOW.
    """
    from scale1_line.growth_moment import (
        SegmentHistory,
        TriggerObservation,
        growth_moment_block,
    )
    from scale1_line.side_store import SideStore

    store = SideStore(pathlib.Path(tempfile.mkdtemp()) / "store")
    block = growth_moment_block(
        trigger=TriggerObservation(
            rule_id="stall_and_grow",
            window_drops=(0.04, 0.003, 0.002, 0.001),
            confirmed_reference=0.04,
            stall_ratio=0.025,
            gradient_rms=(7.1e-4, 6.9e-4),
            gradient_floor=1.3e-5,
            verdicts={"stalled": True, "gradient_healthy": True, "fired": True},
            thresholds={"stall_ratio": 0.10, "gradient_floor_ratio": 0.01},
        ),
        history=SegmentHistory(
            train_loss=(3.1, 3.0, 2.99),
            train_steps=(100, 200, 300),
            validation_loss=(3.2, 3.19),
            validation_steps=(100, 200),
            segment_index=2,
        ),
        optimizer_moments=[{"layer": 0, "exp_avg_rms": 1e-4, "exp_avg_sq_rms": 1e-8}],
        store=store,
    )
    row = {"growth_moment": block}
    row.update(overrides)
    return row


def _probe_block(horizon, steps=12):
    """Every step-aligned series, at one length. The contract checks all of
    them against each other now, so a fixture with two would be asserting the
    other twenty-one may be missing on a completed probe."""
    from scale1_line.row_contract import STEP_ALIGNED_SERIES

    block = {"probe_status": "completed", "steps_requested": steps, "chunk_seal": _chunk_seal(steps)}
    for name in STEP_ALIGNED_SERIES:
        if name == "island_layer_grad_rms_series":
            block[name] = [[0.1]] * steps
        elif name in (
            "loss_status_series",
            "step_abort_reason_series",
            "grad_observation_reason_series",
            "lr_source_series",
        ):
            block[name] = [""] * steps
        else:
            block[name] = [0.1] * steps
    block["loss_status_series"] = ["measured"] * steps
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
