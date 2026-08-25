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

from .lanes import Lane, ProbabilityOrigin, probability_is_wellformed

#: The shared wire format the offline analysis tooling reads.
DATASET_SCHEMA_VERSION = 7

#: This line's own row identity. Bump on any field addition; never back-fill.
ROW_CONTRACT_ID = "scale1_line_row_v1"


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
)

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

    ok, why = _validate_probe(row.get("probe"))
    if not ok:
        return False, why

    ok, why = _validate_anchor(
        row["anchor_observation"],
        int(horizon),
        diverged=bool((row.get("broken") or {}).get("diverge")),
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


def _validate_probe(probe: Any) -> tuple[bool, str]:
    """A probed row must carry its per-step series, step-aligned.

    `probe_status` and `steps_requested` are both required because they answer
    different questions: what the probe was ASKED to do, and what it did. A
    reader that has only one of them cannot tell a completed short probe from
    a truncated long one.
    """
    if probe is None:
        return True, ""
    if not isinstance(probe, dict):
        return False, "probe must be a dict when present"
    for key in ("probe_status", "steps_requested"):
        if key not in probe:
            return False, f"probe.{key} is required"
    loss_series = probe.get("crn_grown_loss_series")
    if loss_series is None:
        return True, ""
    if not isinstance(loss_series, list):
        return False, "probe.crn_grown_loss_series must be a list when present"
    layer_series = probe.get("island_layer_grad_rms_series")
    if not isinstance(layer_series, list):
        return False, (
            "probe.island_layer_grad_rms_series is required for a probed row"
        )
    if len(layer_series) != len(loss_series):
        return False, (
            "probe.island_layer_grad_rms_series must be step-aligned with "
            f"crn_grown_loss_series ({len(layer_series)} vs {len(loss_series)})"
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
