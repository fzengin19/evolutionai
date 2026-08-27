"""The row contract: what one candidate-horizon observation looks like.

Protocol sections 5, 9.3 and 9.5. This is the one place where "written
fresh" needs a qualifier: a contract cannot be invented anew, because the
offline analysis tooling has to be able to read what this line writes. So the
contract is DEFINED here, in this line's own module under its own names, and
its compatibility with the existing analysis tooling is proven by a frozen,
restated expectation in `tests/frozen_expectations/` -- not by importing
anything.

Two version numbers live on every row and they mean different things:

* `dataset_schema_version` is the SHARED wire format the analysis tooling
  reads. It is a contract field name, cited rather than chosen.
* `row_contract_id` is THIS line's own identity for the shape it writes,
  including the field families the protocol adds (sections 5.D-5.G). A field
  added mid-campaign gets a NEW id and old rows are never back-filled
  (protocol section 16.2.7).
"""
from __future__ import annotations

from enum import Enum, IntEnum
from typing import Any

from .capture_schedule import ACTIVATION_SAMPLE_ROWS, capture_steps
from .lanes import Lane, ProbabilityOrigin, probability_is_wellformed

#: The shared wire format the offline analysis tooling reads.
DATASET_SCHEMA_VERSION = 7

#: This line's own row identity. Bump on any field addition; never back-fill.
#: v2 adds the three measurement families of sections 5.D, 5.E and 5.F that v1
#: had modules for but no row slot: analytic cost, the block's effect on the
#: representation, and capability. No row was ever written under v1 -- the
#: bump costs nothing here and would have cost a back-fill a week later.
ROW_CONTRACT_ID = "scale1_line_row_v2"


class Horizon(IntEnum):
    """The measurement horizons of protocol section 4.1, as step counts."""

    PROPOSAL = 0
    N50 = 50
    N125 = 125
    N400 = 400
    N1000 = 1_000
    N3000 = 3_000


#: The four RANKING rungs. The winner comes from these and only these
#: (protocol section 4.8); N3000 is data-only.
RANKING_RUNGS: tuple[Horizon, ...] = (
    Horizon.N50,
    Horizon.N125,
    Horizon.N400,
    Horizon.N1000,
)

#: Horizons at which the fixed-anchor retention suite is scheduled
#: (protocol section 5.B: every horizon a candidate reaches).
ANCHOR_HORIZONS: tuple[int, ...] = (50, 125, 400, 1_000, 3_000)


class AnchorStatus(str, Enum):
    MEASURED = "measured"
    NOT_MEASURED_DIVERGED = "not_measured_diverged"
    NOT_SCHEDULED = "not_scheduled"


class MeasurementStatus(str, Enum):
    """Why a measurement family carries the values it carries.

    Three states, not two, because "we did not run it here" and "it could not
    be run" are different facts about the run and a reader must be able to
    tell them apart. `NOT_MEASURABLE` always carries a reason and is only
    accepted where the row itself shows why -- see `_validate_family`.
    """

    MEASURED = "measured"
    NOT_SCHEDULED = "not_scheduled"
    NOT_MEASURABLE = "not_measurable"


#: The first horizon at which the capability minimal-pair suite runs, and the
#: first at which the two large sets join it (protocol section 5.F). Declared
#: HERE, in the contract, because the contract is what refuses a row that
#: skipped a scheduled set; `capability_probe.sets_for_horizon` reads these
#: rather than restating them, so the schedule cannot become two numbers.
CAPABILITY_FIRST_HORIZON: Horizon = Horizon.N125
CAPABILITY_LARGE_SET_FIRST_HORIZON: Horizon = Horizon.N400

#: The minimal-pair sets, by tier. The names are the set files this line
#: scores -- citations, not names this line chose (protocol H11). They live in
#: the contract for the same reason the horizons do: the contract is what
#: refuses a row that scored three of four scheduled sets.
CAPABILITY_SMALL_SETS: tuple[str, ...] = (
    "makulluk_tr",
    "dunya_bilgisi_tr",
    "tutarlilik_tr",
    "winograd_tr",
)
CAPABILITY_LARGE_SETS: tuple[str, ...] = ("blimp", "turblimp")

#: The pooled Turkish score: the primary signal on that axis, and the only one
#: adequately powered. Required alongside the four diagnostics it pools, so a
#: row can never carry the diagnostics without the signal.
CAPABILITY_POOLED_SET = "pooled_tr"

#: Fields every scored set reports. `n_pairs` and `standard_error` are not
#: decoration: at 20-28 pairs an individual Turkish set has a two-sigma band of
#: about twenty accuracy points, and a row that dropped its own n would let a
#: later analysis forget that.
CAPABILITY_SET_FIELDS: tuple[str, ...] = (
    "name",
    "n_pairs",
    "n_scored",
    "accuracy",
    "chance_baseline",
    "standard_error",
    "delta_vs_base",
    "adequately_powered",
)

#: The analytic cost family (protocol section 5.D). Every one of these comes
#: from the SPEC, so it exists for every candidate at every horizon -- including
#: one that could not be constructed. There is no not-measurable case here and
#: the contract does not offer one.
ANALYTIC_COST_FIELDS: tuple[str, ...] = (
    "flops_per_token",
    "attention_flops_per_token",
    "ffn_flops_per_token",
    "state_bytes_per_token",
    "kv_growth_class",
    "parameter_bytes",
    "model_is_analytic",
)

#: The measured half of section 5.D, from the probe's own clock.
MEASURED_COST_FIELDS: tuple[str, ...] = (
    "step_time_mean_seconds",
    "step_time_std_seconds",
    "throughput_tokens_per_second",
    "forward_only_latency_seconds",
)

#: The memory decomposition of section 5.D: one opaque peak, split.
MEMORY_COST_FIELDS: tuple[str, ...] = (
    "peak_reserved_bytes",
    "parameter_bytes",
    "optimizer_state_bytes",
    "activation_bytes",
    "decomposition_inconsistent",
)

#: The block's effect on the representation (protocol section 5.E).
REPRESENTATION_FIELDS: tuple[str, ...] = (
    "input_output_cosine",
    "relative_residual_norm",
    "effective_rank",
    "output_dimension",
    "sample_size",
)


class CommitOutcome(str, Enum):
    """What the commit gate did with a winner (protocol section 4.10)."""

    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    NOT_A_WINNER = "not_a_winner"


#: Blocks every row carries. A row missing one is a bug, not a degraded
#: measurement -- protocol section 4.12 draws that line explicitly.
REQUIRED_BLOCKS: tuple[str, ...] = (
    "candidate_genome",
    "base_context",
    "selection_context",
    "observation_context",
    "anchor_observation",
    "cost",
    "capability",
    "representation",
    "growth_moment",
)

#: The probe status that means the candidate ran to completion. A family may
#: only claim `not_measurable` when the probe did NOT reach this, which is what
#: stops "not measurable" from becoming a way to skip a measurement quietly.
COMPLETED_PROBE_STATUS = "completed"

#: Every field the selection context must carry. `inclusion_probability` and
#: `probability_origin` are the pair that makes section 4.11 enforceable.
SELECTION_FIELDS: tuple[str, ...] = (
    "source",
    "selection_policy_id",
    "selection_reason",
    "lane",
    "selected_for_horizon",
    "candidate_pool_size",
    "eligible_pool_size",
    "source_quota",
    "inclusion_probability",
    "cumulative_inclusion_probability",
    "probability_origin",
    "stratum_shortfall",
    "diversity_signature",
    "attempt_index",
    "predictor_eligible",
    "decision_input_horizon",
    "decision_id",
)

ANCHOR_FIELDS: tuple[str, ...] = (
    "anchor_plan_id",
    "anchor_plan_version",
    "anchor_fingerprint",
    "base_checkpoint_sha256",
    "horizon",
    "status",
    "n_anchors",
    "base_losses",
    "candidate_losses",
    "loss_deltas",
    "mean_loss_delta",
    "worst_loss_delta",
    "improved_anchor_fraction",
    "measurement_origin",
    "evaluated_at_stage",
)

#: Fields recorded for audit and join, never admissible as predictor input
#: (protocol section 5.H). The row builder stamps every one of them into
#: `selection_context.predictor_eligible = False`'s companion list so an
#: offline feature matrix can drop them mechanically.
PREDICTOR_INELIGIBLE_PATHS: tuple[str, ...] = (
    "candidate_id",
    "candidate_genome.architecture_hash",
    "candidate_genome.spec_hash",
    "selection_context.lane",
    "selection_context.selection_reason",
    "selection_context.inclusion_probability",
    "selection_context.cumulative_inclusion_probability",
    "selection_context.decision_id",
    "base_context.chain_index",
    "base_context.event_index",
    "base_context.tour_index",
    "seeds",
)


def stage_for_horizon(n_steps: int) -> Horizon:
    """Map a step count to its horizon. Raises on an unrecognised count.

    Deliberately strict: the older tooling bucketed arbitrary counts into the
    nearest rung, which quietly accepted a probe that ran a different number
    of steps than it claimed. Under protocol H1 there is no budget-driven
    truncation, so a non-rung count is a bug and must say so.
    """
    n = int(n_steps)
    for horizon in Horizon:
        if n == int(horizon):
            return horizon
    raise ValueError(
        f"{n} is not a protocol horizon; expected one of "
        f"{[int(h) for h in Horizon]}"
    )


def unscheduled_anchor_observation(horizon: int) -> dict[str, Any]:
    """The typed anchor block for a horizon where the suite does not run.

    The block is ALWAYS present so a row is self-describing; its scalars are
    null. Absence and 'not scheduled' are different facts and the row must be
    able to tell them apart.
    """
    block: dict[str, Any] = {key: None for key in ANCHOR_FIELDS}
    block["horizon"] = int(horizon)
    block["status"] = AnchorStatus.NOT_SCHEDULED.value
    return block


def capability_sets_for_horizon(horizon: Horizon | int) -> tuple[str, ...]:
    """Every set name a row at this horizon must carry, pooled score included.

    Empty below `CAPABILITY_FIRST_HORIZON`: the suite is not scheduled at the
    screen, where a hundred candidates would pay for it.
    """
    n = int(horizon)
    if n < int(CAPABILITY_FIRST_HORIZON):
        return ()
    scheduled = CAPABILITY_SMALL_SETS
    if n >= int(CAPABILITY_LARGE_SET_FIRST_HORIZON):
        scheduled = scheduled + CAPABILITY_LARGE_SETS
    return scheduled + (CAPABILITY_POOLED_SET,)


def representation_is_scheduled(horizon: Horizon | int) -> bool:
    """Whether the representation family runs at this horizon.

    Everywhere a candidate is actually docked, which is every horizon but
    PROPOSAL: reading a block's input and output costs a forward pass on a
    small activation sample and answers a question no loss-derived number can.
    """
    return int(horizon) >= int(Horizon.N50)


def _family_block(
    fields: tuple[str, ...], status: MeasurementStatus, reason: str
) -> dict[str, Any]:
    block: dict[str, Any] = {key: None for key in fields}
    block["status"] = status.value
    block["reason"] = reason
    return block


def unscheduled_capability_observation(horizon: int) -> dict[str, Any]:
    """The typed capability block for a horizon where the suite does not run."""
    return {
        "status": MeasurementStatus.NOT_SCHEDULED.value,
        "reason": f"the capability suite is not scheduled at N={int(horizon)}",
        "sets": {},
        "primary_turkish_signal": CAPABILITY_POOLED_SET,
        "diagnostic_only": list(CAPABILITY_SMALL_SETS),
        "absolute_accuracy_may_be_contaminated": True,
    }


def unmeasurable_capability_observation(reason: str) -> dict[str, Any]:
    """The typed capability block for a candidate that could not be scored.

    A candidate that never constructed has no network to score, which is a
    fact about the candidate rather than a gap in the collection. The reason
    is required and the contract checks the row agrees with it.
    """
    return {
        "status": MeasurementStatus.NOT_MEASURABLE.value,
        "reason": str(reason),
        "sets": {},
        "primary_turkish_signal": CAPABILITY_POOLED_SET,
        "diagnostic_only": list(CAPABILITY_SMALL_SETS),
        "absolute_accuracy_may_be_contaminated": True,
    }


def unscheduled_representation_observation(horizon: int) -> dict[str, Any]:
    return _family_block(
        REPRESENTATION_FIELDS,
        MeasurementStatus.NOT_SCHEDULED,
        f"the representation family is not scheduled at N={int(horizon)}",
    )


def unmeasurable_representation_observation(reason: str) -> dict[str, Any]:
    return _family_block(
        REPRESENTATION_FIELDS, MeasurementStatus.NOT_MEASURABLE, str(reason)
    )


def validate_row(row: dict[str, Any]) -> tuple[bool, str]:
    """Check one row against the contract. Returns `(ok, reason)`.

    The caller decides what a failure means. Protocol section 4.12 makes that
    decision for collection: a rejected row is an integrity failure, which
    writes a halt marker and touches the stop sentinel BEFORE raising, because
    a bare raise inside the recipe would be caught by the growth controller
    and silently downgraded to a rollback.
    """
    if not isinstance(row, dict):
        return False, "row must be a dict"
    if row.get("dataset_schema_version") != DATASET_SCHEMA_VERSION:
        return False, (
            f"dataset_schema_version must be {DATASET_SCHEMA_VERSION}, "
            f"got {row.get('dataset_schema_version')!r}"
        )
    if not row.get("row_contract_id"):
        return False, "row_contract_id must be non-empty"

    for key in REQUIRED_BLOCKS:
        if not isinstance(row.get(key), dict):
            return False, f"{key} must be a dict"

    try:
        horizon = stage_for_horizon(row["N"])
    except (KeyError, TypeError, ValueError) as exc:
        return False, f"invalid probe horizon: {exc}"

    ok, why = _validate_selection(row["selection_context"], horizon)
    if not ok:
        return False, why

    observation = row["observation_context"]
    if observation.get("stage_value") != int(horizon):
        return False, (
            f"observation_context.stage_value must equal N ({int(horizon)}), "
            f"got {observation.get('stage_value')!r}"
        )

    ok, why = _validate_health(row)
    if not ok:
        return False, why

    ok, why = _validate_probe(row.get("probe"), horizon=int(horizon))
    if not ok:
        return False, why

    ok, why = _validate_anchor(
        row["anchor_observation"],
        int(horizon),
        diverged=bool((row.get("broken") or {}).get("diverge")),
    )
    if not ok:
        return False, why

    probe_completed = (
        (row.get("probe") or {}).get("probe_status") == COMPLETED_PROBE_STATUS
    )

    ok, why = _validate_growth_moment(row["growth_moment"])
    if not ok:
        return False, why

    ok, why = _validate_cost(
        row["cost"], horizon=int(horizon), probe_completed=probe_completed
    )
    if not ok:
        return False, why

    ok, why = _validate_capability(
        row["capability"], int(horizon), probe_completed=probe_completed
    )
    if not ok:
        return False, why

    ok, why = _validate_representation(
        row["representation"], int(horizon), probe_completed=probe_completed
    )
    if not ok:
        return False, why

    genome = row["candidate_genome"]
    if not genome.get("architecture_hash"):
        return False, "candidate_genome.architecture_hash must be non-empty"
    layers = genome.get("layers")
    if not isinstance(layers, list) or not layers:
        return False, "candidate_genome.layers must be a non-empty list"

    return True, ""


def _validate_selection(selection: dict[str, Any], horizon: Horizon) -> tuple[bool, str]:
    for key in SELECTION_FIELDS:
        if key not in selection:
            return False, f"selection_context.{key} is required"
    if not selection.get("selection_policy_id"):
        return False, "selection_context.selection_policy_id must be non-empty"
    try:
        lane = Lane(selection["lane"])
    except ValueError:
        return False, f"selection_context.lane {selection['lane']!r} is not a typed lane"
    try:
        origin = ProbabilityOrigin(selection["probability_origin"])
    except ValueError:
        return False, (
            f"selection_context.probability_origin "
            f"{selection['probability_origin']!r} is not a typed origin"
        )
    ok, why = probability_is_wellformed(
        lane, selection["inclusion_probability"], origin
    )
    if not ok:
        return False, f"selection_context: {why}"
    from .lanes import CENSUS_ORIGIN, LANE_PROBABILITY_ORIGIN

    # A census may appear under any lane label: at N50 nobody is selected, so
    # the lane's rank-cut origin does not describe how the row got there.
    if origin is CENSUS_ORIGIN:
        if int(selection["selected_for_horizon"]) != int(Horizon.N50):
            return False, (
                f"selection_context: {CENSUS_ORIGIN.value} is only legal at "
                f"the screen (N={int(Horizon.N50)}), got "
                f"N={selection['selected_for_horizon']}"
            )
        return True, ""
    if origin is not LANE_PROBABILITY_ORIGIN[lane]:
        return False, (
            f"lane {lane.value} must carry origin "
            f"{LANE_PROBABILITY_ORIGIN[lane].value}, got {origin.value}"
        )
    if int(selection.get("candidate_pool_size", 0)) < 1:
        return False, "selection_context.candidate_pool_size must be positive"
    if int(selection.get("source_quota", -1)) < 0:
        return False, "selection_context.source_quota must be non-negative"
    if int(selection.get("stratum_shortfall", -1)) < 0:
        return False, "selection_context.stratum_shortfall must be non-negative"
    if int(selection.get("attempt_index", -1)) < 0:
        return False, "selection_context.attempt_index must be non-negative"
    if int(selection.get("selected_for_horizon", -1)) != int(horizon):
        return False, (
            "selection_context.selected_for_horizon must equal N "
            f"({int(horizon)}), got {selection.get('selected_for_horizon')!r}"
        )
    return True, ""


def _validate_health(row: dict[str, Any]) -> tuple[bool, str]:
    hard = row.get("hard_broken")
    quarantined = row.get("quarantined")
    if not isinstance(hard, bool) or not isinstance(quarantined, bool):
        return False, "hard_broken and quarantined must be booleans"
    if hard and quarantined:
        return False, (
            "hard_broken and quarantined are mutually exclusive: a hard flag "
            "eliminates, quarantine only excludes from ranked selection"
        )
    if bool(row.get("objective_broken")) != (hard or quarantined):
        return False, "objective_broken must equal hard_broken OR quarantined"
    recovery = row.get("recovery")
    if not isinstance(recovery, dict):
        return False, "recovery block is required"
    if "recovered" not in recovery or not recovery.get("criterion_id"):
        return False, "recovery block requires criterion_id and recovered"
    broken = row.get("broken")
    if not isinstance(broken, dict) or "loss_spike" not in broken:
        return False, "broken block with loss_spike is required"
    return True, ""


#: Every step-aligned series a probed row carries. The contract owns this
#: list, and `test_step_series` asserts it matches what `StepSeries` actually
#: emits -- two independent statements of one fact, so a series added to the
#: collector and forgotten here fails a test instead of quietly escaping the
#: alignment check.
STEP_ALIGNED_SERIES: tuple[str, ...] = (
    "crn_grown_loss_series",
    "island_layer_grad_rms_series",
    "island_grad_rms_series",
    "gate_value_series",
    "xz_rel_dist_series",
    "lr_series",
    "step_time_series",
    "loss_status_series",
    "step_abort_reason_series",
    "window_tokens_series",
    "grad_pre_clip_norm_series",
    "grad_clipped_series",
    "grad_finite_series",
    "grad_observation_reason_series",
    "gate_pre_projection_series",
    "observer_seconds_series",
    "lr_source_series",
    "island_weight_norm_series",
    "island_distance_from_init_series",
    "island_update_norm_series",
    "update_to_weight_ratio_series",
    "grad_to_weight_ratio_series",
    "allocated_bytes_series",
)


def _validate_probe(probe: Any, *, horizon: int) -> tuple[bool, str]:
    """A probed row must carry its per-step series, all of them, step-aligned.

    Three things this used to let through, and section 9.5 names all three:

    * `probe is None` returned valid. A row at a real horizon with no probe
      block at all is not a degraded measurement, it is a row about a probe
      that left no trace. Only a PROPOSAL row legitimately has none.
    * a null `crn_grown_loss_series` returned valid EARLY, before any other
      series was looked at -- so the one row shape most likely to be hollow
      was the one shape that skipped every check.
    * only the layer-gradient series was length-checked. Twenty-two others
      could be any length, or missing, and the row still validated. Section
      9.5 says every step-aligned series is checked against every other AND
      against `steps_requested`.

    `probe_status` and `steps_requested` are both required because they answer
    different questions: what the probe was ASKED to do, and what it did. A
    reader that has only one of them cannot tell a completed short probe from
    a truncated long one.
    """
    if int(horizon) == Horizon.PROPOSAL:
        return True, ""
    if not isinstance(probe, dict):
        return False, (
            "probe is required on every row at a real horizon; a row whose "
            "probe left no block is a row about a probe that left no trace"
        )
    for key in ("probe_status", "steps_requested"):
        if key not in probe:
            return False, f"probe.{key} is required"

    lengths: dict[str, int] = {}
    for name in STEP_ALIGNED_SERIES:
        series = probe.get(name)
        if not isinstance(series, list):
            return False, (
                f"probe.{name} is required on a probed row and must be a list; "
                "a missing series cannot be told from an unmeasured one"
            )
        lengths[name] = len(series)

    distinct = set(lengths.values())
    if len(distinct) != 1:
        ragged = {name: n for name, n in lengths.items() if n != lengths[STEP_ALIGNED_SERIES[0]]}
        return False, (
            "probe series are not step-aligned: "
            f"{STEP_ALIGNED_SERIES[0]} has {lengths[STEP_ALIGNED_SERIES[0]]} "
            f"entries and {ragged} disagree. An offline reader joining step 40 "
            "of one series to step 39 of another produces features that are "
            "plausible and wrong"
        )

    steps = distinct.pop()
    ok, why = _validate_chunk_seal(probe.get("chunk_seal"), steps=steps)
    if not ok:
        return False, why

    if probe.get("probe_status") != COMPLETED_PROBE_STATUS:
        return True, ""
    try:
        requested = int(probe["steps_requested"])
    except (TypeError, ValueError):
        return False, "probe.steps_requested must be an integer"
    if steps != requested:
        return False, (
            f"the probe reports completed with {steps} recorded steps against "
            f"{requested} requested; a completed probe carries every step it "
            "was asked for, and a shorter one is a truncated run wearing a "
            "completed label"
        )
    if steps == 0:
        return False, (
            "the probe reports completed with no steps at all; that is a "
            "hollow row with a green status, which is this line's own "
            "recurring defect"
        )
    return True, ""


def _family_status(
    block: Any, family: str
) -> tuple[MeasurementStatus | None, str]:
    """The typed status of a measurement family, or why it has none."""
    if not isinstance(block, dict):
        return None, f"{family} must be a dict"
    try:
        return MeasurementStatus(block.get("status")), ""
    except ValueError:
        return None, f"{family}.status {block.get('status')!r} is not typed"


def _validate_not_measurable(
    block: dict[str, Any], family: str, *, probe_completed: bool
) -> tuple[bool, str]:
    """What a family must show before it may say it could not be measured.

    Two things, and they are the whole point of the state existing. A reason,
    because "not measurable" without one is indistinguishable from a shrug.
    And a PROBE that did not complete, because a candidate that trained for
    its full horizon demonstrably had a network to measure -- if the family is
    empty there, the collection skipped it, and a skipped measurement is
    exactly the failure this line keeps producing.
    """
    if not str(block.get("reason") or "").strip():
        return False, f"{family} not_measurable requires a reason"
    if probe_completed:
        return False, (
            f"{family} claims not_measurable while the probe COMPLETED; a "
            "candidate that ran its full horizon had a network to measure, so "
            "this is a skipped measurement, not an impossible one"
        )
    return True, ""


def _validate_cost(
    cost: dict[str, Any], *, horizon: int, probe_completed: bool
) -> tuple[bool, str]:
    """Section 5.D. The analytic half is required unconditionally.

    Every analytic quantity comes from the SPEC, so it exists before a single
    step is spent and it exists even for a candidate that could not be built.
    A row that omits it is not a degraded measurement, it is a row that threw
    away the only cost signal available at proposal stage.
    """
    status, why = _family_status(cost, "cost")
    if status is None:
        return False, why
    if status is MeasurementStatus.NOT_SCHEDULED:
        return False, (
            "cost is never unscheduled: the analytic family is computed from "
            "the spec and costs nothing to record"
        )

    analytic = cost.get("analytic")
    if not isinstance(analytic, dict):
        return False, "cost.analytic must be a dict on every row"
    for key in ANALYTIC_COST_FIELDS:
        if analytic.get(key) is None:
            return False, f"cost.analytic.{key} is required on every row"
    if analytic.get("model_is_analytic") is not True:
        return False, (
            "cost.analytic.model_is_analytic must be True: these numbers are a "
            "model, and a reader must never mistake them for measurements"
        )
    if not isinstance(analytic.get("kv_growth_class"), str):
        return False, "cost.analytic.kv_growth_class must be a string"

    ok, why = _validate_memory_trace(cost.get("memory_trace"), horizon=horizon)
    if not ok:
        return False, why

    if status is MeasurementStatus.NOT_MEASURABLE:
        return _validate_not_measurable(cost, "cost", probe_completed=probe_completed)

    for name, fields in (
        ("measured", MEASURED_COST_FIELDS),
        ("memory", MEMORY_COST_FIELDS),
    ):
        block = cost.get(name)
        if not isinstance(block, dict):
            return False, f"cost.{name} must be a dict when cost is measured"
        for key in fields:
            if key not in block:
                return False, f"cost.{name}.{key} is required when cost is measured"
    if not isinstance(cost["measured"].get("step_time_mean_seconds"), (int, float)):
        return False, (
            "cost.measured.step_time_mean_seconds must be numeric when measured; "
            "a null there means the clock recorded nothing"
        )
    return True, ""


#: The four moments of the section 6.4 trace, in the only order that means
#: what section 6.4 says it means.
MEMORY_TRACE_POINTS: tuple[str, ...] = (
    "before_dock",
    "after_dock",
    "peak",
    "after_restore",
)


#: The three sections of the section 6.5 growth-moment block.
GROWTH_MOMENT_SECTIONS: tuple[str, ...] = (
    "trigger",
    "segment_history",
    "optimizer_moments",
)


def _validate_chunk_seal(seal: Any, *, steps: int) -> tuple[bool, str]:
    """Section 6.7, checked as far as a ROW can check it.

    The validator cannot reach the store, so it cannot prove the chunks
    concatenate to the series beside them. It proves what the row carries:
    that the seal exists, that its chunks are ordered, and that their step
    ranges cover the probe CONTIGUOUSLY -- no gap and no overlap. A gapped
    seal would claim durability for steps that were never written, and a probe
    that died would recover a series that is silently step-misaligned.

    Byte equality belongs to the integrity pass and the section 12 gate, where
    the row and the store are both in hand.
    """
    if not isinstance(seal, dict) or not seal:
        return False, (
            "probe.chunk_seal is required on a probed row; without it nothing "
            "records whether the probe's measurements were made durable as it "
            "ran, which is the difference between losing one step and losing "
            "three thousand"
        )
    try:
        status = MeasurementStatus(seal.get("status"))
    except ValueError:
        return False, f"probe.chunk_seal.status {seal.get('status')!r} is not typed"
    chunks = seal.get("chunks")
    if not isinstance(chunks, list):
        return False, "probe.chunk_seal.chunks must be a list"
    if status is MeasurementStatus.NOT_MEASURABLE:
        if not str(seal.get("reason", "")).strip():
            return False, (
                "probe.chunk_seal is not_measurable with no reason; an absent "
                "journal that does not say why cannot be told from one nobody "
                "ran"
            )
        return True, ""
    if status is not MeasurementStatus.MEASURED:
        return False, (
            f"probe.chunk_seal is {status.value}; a probe either journalled or "
            "could not, and there is no horizon at which it is unscheduled"
        )

    expected = 0
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict) or not chunk.get("digest"):
            return False, (
                f"probe.chunk_seal.chunks[{index}] references no stored bytes"
            )
        if int(chunk.get("chunk_index", -1)) != index:
            return False, (
                f"probe.chunk_seal.chunks[{index}] is chunk "
                f"{chunk.get('chunk_index')!r}; the seal must be ordered"
            )
        if int(chunk.get("step_start", -1)) != expected:
            return False, (
                f"probe.chunk_seal.chunks[{index}] starts at "
                f"{chunk.get('step_start')!r} after {expected} sealed steps; "
                "a gap or an overlap makes a recovered series step-misaligned"
            )
        expected = int(chunk.get("step_end", -1))
    if expected != int(steps):
        return False, (
            f"probe.chunk_seal covers {expected} steps against {steps} the "
            "probe recorded; the seal must account for every step or it is "
            "claiming durability the journal did not provide"
        )
    return True, ""


def _validate_growth_moment(block: Any) -> tuple[bool, str]:
    """Section 6.5, on the CANDIDATE row.

    Structure only. Whether the sections were actually MEASURED is the
    integrity report's business, because while `admission` is unwritten an
    honest `not_measurable` is the true state of the line and refusing it here
    would make the contract block work rather than catch a defect.

    What is refused is a section that reports nothing and does not say why. An
    absent measurement with no reason is indistinguishable from one nobody
    attempted, and those are different findings.
    """
    if not isinstance(block, dict):
        return False, (
            "growth_moment is required on every row; the growth context is "
            "fixed before any candidate is probed, so there is no horizon at "
            "which it does not exist"
        )
    for name in GROWTH_MOMENT_SECTIONS:
        section = block.get(name)
        if not isinstance(section, dict):
            return False, f"growth_moment.{name} is required"
        try:
            status = MeasurementStatus(section.get("status"))
        except ValueError:
            return False, (
                f"growth_moment.{name}.status {section.get('status')!r} is not typed"
            )
        if status is MeasurementStatus.NOT_SCHEDULED:
            return False, (
                f"growth_moment.{name} is never unscheduled: the growth moment "
                "happens once per event whether or not anything recorded it"
            )
        if status is MeasurementStatus.NOT_MEASURABLE and not str(
            section.get("reason", "")
        ).strip():
            return False, (
                f"growth_moment.{name} is not_measurable with no reason; an "
                "absent measurement that does not say why cannot be told from "
                "one nobody attempted"
            )
        # The two stored sections must reference bytes when they claim to be
        # measured. This is the capture-point rule of section 6.3, which was
        # closed there and reopened one section over: `measured` with no
        # digest is a section claiming a payload that is not in the store,
        # invisible until someone tries to read it.
        if (
            status is MeasurementStatus.MEASURED
            and name in ("segment_history", "optimizer_moments")
            and not section.get("digest")
        ):
            return False, (
                f"growth_moment.{name} is measured but references no stored "
                "bytes; a section that claims a payload the store does not "
                "hold fails only when someone finally reads it"
            )
    return True, ""


def _validate_memory_trace(trace: Any, *, horizon: int) -> tuple[bool, str]:
    """Section 6.4, checked against the row rather than trusted to the writer.

    The ORDER is the thing being checked, not just the presence of four
    blocks. `before_dock` taken after the dock would turn "the cost of holding
    this candidate" into its negative and every row would still validate --
    which is why this reads the sequence rather than counting entries.

    The trace is required on every row of an ATTEMPTED PROBE, including a
    candidate nothing could build: `before_dock` and `after_restore` exist
    whether or not a dock succeeded, and a dock that raised partway can still
    have leaked. A proposal row is the one exception -- no probe was attempted
    there, so none of the four moments happened, and demanding a trace would
    force a row to invent four readings.
    """
    if int(horizon) == Horizon.PROPOSAL:
        return True, ""
    if not isinstance(trace, dict):
        return False, (
            "cost.memory_trace is required on every row; the two points that "
            "bracket the probe exist even when the dock failed"
        )
    points = trace.get("points")
    if not isinstance(points, list):
        return False, "cost.memory_trace.points must be a list"
    names = [point.get("point") if isinstance(point, dict) else None for point in points]
    if tuple(names) != MEMORY_TRACE_POINTS:
        return False, (
            f"cost.memory_trace visits {tuple(names)}; section 6.4 fixes the "
            f"order as {MEMORY_TRACE_POINTS}, and a reordering silently "
            "changes what each difference means"
        )
    for index, point in enumerate(points):
        try:
            point_status = MeasurementStatus(point.get("status"))
        except ValueError:
            return False, (
                f"cost.memory_trace.points[{index}].status "
                f"{point.get('status')!r} is not typed"
            )
        if point_status is MeasurementStatus.MEASURED:
            if point.get("allocated_bytes") is None:
                return False, (
                    f"cost.memory_trace.points[{index}] is measured with no "
                    "allocated_bytes; the reading is the point"
                )
        elif point_status is MeasurementStatus.NOT_MEASURABLE:
            if not str(point.get("reason", "")).strip():
                return False, (
                    f"cost.memory_trace.points[{index}] is not_measurable with "
                    "no reason"
                )
        else:
            return False, (
                f"cost.memory_trace.points[{index}] is {point_status.value}; a "
                "trace point is taken or it is unmeasurable -- the four moments "
                "are not a schedule that can be off"
            )
    leak = trace.get("leak_bytes")
    if leak is not None and not isinstance(leak, int):
        return False, "cost.memory_trace.leak_bytes must be an integer or null"
    if trace.get("leaked") is not (leak is not None and leak > 0):
        return False, (
            "cost.memory_trace.leaked disagrees with leak_bytes; the flag is "
            "derived from the number and must not be set independently"
        )
    return True, ""


def _validate_capability(
    capability: dict[str, Any], horizon: int, *, probe_completed: bool
) -> tuple[bool, str]:
    """Section 5.F. Every set the horizon schedules must be on the row.

    Not "a capability block is present" -- the sets themselves. A row carrying
    three of four scheduled sets has lost a quarter of the only family that
    looks at the model's OUTPUT rather than its training objective, and it
    would otherwise look complete.
    """
    status, why = _family_status(capability, "capability")
    if status is None:
        return False, why
    scheduled = capability_sets_for_horizon(horizon)

    if not scheduled:
        if status is not MeasurementStatus.NOT_SCHEDULED:
            return False, f"the capability suite must be not_scheduled at N={horizon}"
        return True, ""
    if status is MeasurementStatus.NOT_SCHEDULED:
        return False, (
            f"a real collection must score the capability suite at scheduled "
            f"N={horizon}, never leave it not_scheduled"
        )
    if status is MeasurementStatus.NOT_MEASURABLE:
        return _validate_not_measurable(
            capability, "capability", probe_completed=probe_completed
        )

    sets = capability.get("sets")
    if not isinstance(sets, dict):
        return False, "capability.sets must be a dict when measured"
    for name in scheduled:
        score = sets.get(name)
        if not isinstance(score, dict):
            return False, (
                f"capability.sets.{name} is scheduled at N={horizon} and is "
                "missing from a measured row"
            )
        for key in CAPABILITY_SET_FIELDS:
            if key not in score:
                return False, f"capability.sets.{name}.{key} is required"
        n_pairs = score.get("n_pairs")
        if not isinstance(n_pairs, int) or n_pairs <= 0:
            return False, (
                f"capability.sets.{name}.n_pairs must be a positive count; a "
                "set scored over nothing is an empty field wearing a number"
            )
    if capability.get("primary_turkish_signal") != CAPABILITY_POOLED_SET:
        return False, (
            f"capability.primary_turkish_signal must name {CAPABILITY_POOLED_SET}: "
            "the individual Turkish sets are diagnostics, not labels"
        )
    return True, ""


def _validate_representation(
    representation: dict[str, Any], horizon: int, *, probe_completed: bool
) -> tuple[bool, str]:
    """Section 5.E. Measured means a real activation sample was read.

    `sample_size` and `output_dimension` are checked rather than the three
    quantities themselves, deliberately: a block whose output is all zeros
    yields a null cosine and a null effective rank, and that is a FINDING about
    a dead block, not a failed measurement. An empty sample is the failure.
    """
    status, why = _family_status(representation, "representation")
    if status is None:
        return False, why
    scheduled = representation_is_scheduled(horizon)

    if not scheduled:
        if status is not MeasurementStatus.NOT_SCHEDULED:
            return False, (
                f"the representation family must be not_scheduled at N={horizon}"
            )
        return True, ""
    if status is MeasurementStatus.NOT_SCHEDULED:
        return False, (
            f"a real collection must read the block's effect on the "
            f"representation at scheduled N={horizon}, never leave it "
            "not_scheduled"
        )
    if status is MeasurementStatus.NOT_MEASURABLE:
        # The captures list is checked HERE too, not only on the measured
        # branch. A writer that omitted the key entirely would otherwise sail
        # through the branch that carries no reading -- which is the branch a
        # broken capture path actually takes.
        if not isinstance(representation.get("captures"), list):
            return False, (
                "representation.captures must be a list even when the family "
                "is not measurable; an absent key and an empty schedule are "
                "different findings"
            )
        return _validate_not_measurable(
            representation, "representation", probe_completed=probe_completed
        )

    ok, why = _validate_captures(
        representation.get("captures"), horizon, probe_completed=probe_completed
    )
    if not ok:
        return False, why
    for key in REPRESENTATION_FIELDS:
        if key not in representation:
            return False, f"representation.{key} is required"
    for key in ("sample_size", "output_dimension"):
        value = representation.get(key)
        if not isinstance(value, int) or value <= 0:
            return False, (
                f"representation.{key} must be a positive count when measured; "
                "a zero there means the activation sample was empty and the "
                "three quantities describe nothing"
            )
    if representation["sample_size"] != ACTIVATION_SAMPLE_ROWS:
        return False, (
            f"representation.sample_size is {representation['sample_size']}, "
            f"not the pre-registered {ACTIVATION_SAMPLE_ROWS}; effective rank "
            "over a dim-wide output is capped at the row count, so a shorter "
            "sample reports a bound as though it were a measurement"
        )
    return True, ""


#: Every field one section 9.6 capture point carries.
CAPTURE_POINT_FIELDS: tuple[str, ...] = ("step_index", "status", "reason", "input", "output")


def _validate_captures(
    captures: Any, horizon: int, *, probe_completed: bool
) -> tuple[bool, str]:
    """The section 9.6 schedule, checked against the row rather than trusted.

    The strict case is the one that matters: a probe that RAN TO COMPLETION
    must carry exactly the pre-registered step indices, no more and no fewer.
    That is what makes "the schedule does not vary by candidate" a property of
    the data instead of a property of the code that wrote it -- a capture path
    that quietly stopped firing would otherwise produce rows that validate.
    """
    if not isinstance(captures, list):
        return False, (
            "representation.captures is required when the family is scheduled; "
            "a measured cosine with no capture list is one reading wearing the "
            "costume of a series"
        )
    seen: list[int] = []
    for index, point in enumerate(captures):
        if not isinstance(point, dict):
            return False, f"representation.captures[{index}] is not a block"
        for key in CAPTURE_POINT_FIELDS:
            if key not in point:
                return False, f"representation.captures[{index}].{key} is required"
        try:
            status = MeasurementStatus(point.get("status"))
        except ValueError:
            return False, (
                f"representation.captures[{index}].status "
                f"{point.get('status')!r} is not typed"
            )
        if status is MeasurementStatus.MEASURED:
            for side in ("input", "output"):
                if not isinstance(point.get(side), dict) or not point[side].get("digest"):
                    return False, (
                        f"representation.captures[{index}].{side} must reference "
                        "stored bytes when the point is measured"
                    )
                shape = point[side].get("shape")
                if (
                    not isinstance(shape, list)
                    or not shape
                    or int(shape[0]) != ACTIVATION_SAMPLE_ROWS
                ):
                    return False, (
                        f"representation.captures[{index}].{side} has shape "
                        f"{shape!r}; the pre-registered geometry is "
                        f"{ACTIVATION_SAMPLE_ROWS} rows, and a schedule that "
                        "may not shrink is worth nothing if the SAMPLE may"
                    )
        elif status is MeasurementStatus.NOT_MEASURABLE:
            if not str(point.get("reason", "")).strip():
                return False, (
                    f"representation.captures[{index}] is not_measurable with no "
                    "reason; a gap in the schedule must say why it is there"
                )
        else:
            return False, (
                f"representation.captures[{index}] is {status.value}; a capture "
                "point is taken or it is unmeasurable, never unscheduled -- the "
                "schedule decides which steps exist, not which are skipped"
            )
        step = point.get("step_index")
        if not isinstance(step, int) or step < 0:
            return False, (
                f"representation.captures[{index}].step_index must be a step number"
            )
        if seen and step <= seen[-1]:
            return False, (
                "representation.captures must ascend by step index; "
                f"{step} follows {seen[-1]}"
            )
        seen.append(step)

    expected = capture_steps(int(horizon))
    if probe_completed:
        if tuple(seen) != expected:
            return False, (
                f"representation.captures visited {tuple(seen)} but the "
                f"pre-registered schedule for N={horizon} is {expected}; a "
                "completed probe takes every point or the schedule varied"
            )
        return True, ""
    unknown = [step for step in seen if step not in expected]
    if unknown:
        return False, (
            f"representation.captures visited {unknown}, which the schedule for "
            f"N={horizon} does not contain"
        )
    return True, ""


def _validate_anchor(
    anchor: dict[str, Any], horizon: int, *, diverged: bool
) -> tuple[bool, str]:
    for key in ANCHOR_FIELDS:
        if key not in anchor:
            return False, f"anchor_observation.{key} is required"
    try:
        status = AnchorStatus(anchor.get("status"))
    except ValueError:
        return False, f"anchor_observation.status {anchor.get('status')!r} is not typed"
    scheduled = int(horizon) in ANCHOR_HORIZONS
    if not scheduled and status is not AnchorStatus.NOT_SCHEDULED:
        return False, f"anchor suite must be not_scheduled at N={horizon}"
    if scheduled and status is AnchorStatus.NOT_SCHEDULED:
        return False, (
            f"a real collection must measure or mark diverged the anchor suite "
            f"at scheduled N={horizon}, never leave it not_scheduled"
        )
    if status is AnchorStatus.NOT_MEASURED_DIVERGED and not diverged:
        return False, (
            "anchor_observation not_measured_diverged requires broken.diverge"
        )
    if status is AnchorStatus.MEASURED:
        for key in ("base_losses", "candidate_losses", "loss_deltas"):
            value = anchor.get(key)
            if not isinstance(value, list) or not value:
                return False, f"anchor_observation.{key} must be a non-empty list"
        n_anchors = anchor.get("n_anchors")
        if not isinstance(n_anchors, int) or n_anchors != len(anchor["loss_deltas"]):
            return False, "anchor_observation.n_anchors must match loss_deltas length"
        for key in ("mean_loss_delta", "worst_loss_delta", "improved_anchor_fraction"):
            if not isinstance(anchor.get(key), (int, float)):
                return False, f"anchor_observation.{key} must be numeric when measured"
        if not anchor.get("anchor_fingerprint"):
            return False, "anchor_observation.anchor_fingerprint required when measured"
    return True, ""
