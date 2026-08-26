"""Turn one probe observation plus the live chain context into one row.

Protocol section 9.5. This is the highest-risk module in the line -- the
feasibility audit named it as such -- because the chain context it needs is
scattered across several live objects and the row it must produce is wide.
The risk is contained by construction: the builder OWNS no state, resolves
the context through `ChainContextResolver.resolve()` on every call, and every
row it emits is validated before it is returned.
"""
from __future__ import annotations

from typing import Any, Mapping

from .chain_context import ChainContextResolver
from .growth_moment import unobserved_growth_moment
from .lanes import Lane
from .row_contract import (
    DATASET_SCHEMA_VERSION,
    PREDICTOR_INELIGIBLE_PATHS,
    ROW_CONTRACT_ID,
    Horizon,
    stage_for_horizon,
    unscheduled_anchor_observation,
    unscheduled_capability_observation,
    unscheduled_representation_observation,
    validate_row,
)
from .sampling import Draw, cumulative_probability


class RowContractError(RuntimeError):
    """A row failed its own contract.

    Raised by the builder rather than returned, because a malformed row is an
    inconsistency in the RECORD, not a fact about the run -- protocol section
    4.12 keeps those two apart. The caller in a live collection must write its
    halt marker and touch the stop sentinel before letting this propagate: the
    growth controller catches exceptions raised inside the recipe and converts
    them into a rollback, so a bare raise would be silently downgraded.
    """


class RowBuilder:
    """Builds one candidate-horizon row.

    Args:
        resolver: the live chain-context resolver. Read on EVERY build.
        selection_policy_id: identifies the pre-registered promotion policy
            these rows were collected under, so a later policy change is
            visible in the data instead of invisible.
        preregistration_id: the pre-registration the row was collected under.
    """

    def __init__(
        self,
        *,
        resolver: ChainContextResolver,
        selection_policy_id: str,
        preregistration_id: str,
    ) -> None:
        self._resolver = resolver
        self._selection_policy_id = str(selection_policy_id)
        self._preregistration_id = str(preregistration_id)

    def build(
        self,
        *,
        candidate_id: str,
        genome: Mapping[str, Any],
        horizon: Horizon | int,
        draw: Draw,
        candidate_pool_size: int,
        attempt_index: int = 0,
        probe: Mapping[str, Any] | None = None,
        features: Mapping[str, Any] | None = None,
        anchor_observation: Mapping[str, Any] | None = None,
        health: Mapping[str, Any] | None = None,
        recovery: Mapping[str, Any] | None = None,
        cost: Mapping[str, Any] | None = None,
        mechanism: Mapping[str, Any] | None = None,
        capability: Mapping[str, Any] | None = None,
        representation: Mapping[str, Any] | None = None,
        serial_labels: Mapping[str, Any] | None = None,
        probability_chain: tuple[float | None, ...] = (),
        diversity_signature: str | None = None,
        decision_id: str | None = None,
        commit_outcome: str | None = None,
        growth_moment: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build and validate one row. Raises `RowContractError` on failure."""
        stage = stage_for_horizon(int(horizon))
        if candidate_id not in draw.members:
            raise RowContractError(
                f"candidate {candidate_id!r} is not a member of the "
                f"{draw.lane.value} draw it is being recorded under; a row "
                "must not claim a membership the draw ledger does not show"
            )
        context = self._resolver.resolve()
        health_block = dict(health or {})
        broken = dict(health_block.get("broken") or {})
        broken.setdefault("loss_spike", False)
        hard_broken = bool(health_block.get("hard_broken", False))
        quarantined = bool(health_block.get("quarantined", False))

        chain = tuple(probability_chain) or (draw.inclusion_probability,)

        row: dict[str, Any] = {
            "dataset_schema_version": DATASET_SCHEMA_VERSION,
            "row_contract_id": ROW_CONTRACT_ID,
            "preregistration_id": self._preregistration_id,
            "candidate_id": str(candidate_id),
            "N": int(stage),
            "candidate_genome": dict(genome),
            "base_context": self._base_context(context),
            "selection_context": self._selection_context(
                draw=draw,
                stage=stage,
                candidate_pool_size=int(candidate_pool_size),
                attempt_index=int(attempt_index),
                probability_chain=chain,
                diversity_signature=diversity_signature,
                decision_id=decision_id,
            ),
            # Section 6.5, on the CANDIDATE row and not only on the event's
            # opening row. A row that can reach its own growth context only by
            # joining an event log is a row whose context an offline reader
            # has to reconstruct, and a reconstruction is a step where it can
            # go missing. It is predictor-eligible unlike the lane and stratum
            # fields of section 5.H: the growth moment is fixed before any
            # candidate is probed, so it cannot carry an outcome back into the
            # features, and it is identical across the candidates of one event
            # so it discriminates nothing within one.
            "growth_moment": dict(
                growth_moment
                if growth_moment is not None
                else unobserved_growth_moment(
                    "the row builder was given no growth moment for this event"
                )
            ),
            "observation_context": {
                "stage_value": int(stage),
                "round_index": context.round_index,
                "global_step": context.global_step,
                "tokens_consumed": context.tokens_consumed,
                "last_validation_loss": context.last_validation_loss,
                "corpus_consumed_fraction": context.corpus_consumed_fraction,
            },
            "anchor_observation": dict(
                anchor_observation or unscheduled_anchor_observation(int(stage))
            ),
            # The same rule as the anchor suite, for the same reason: the
            # default a caller falls back to says NOT SCHEDULED, and the
            # contract rejects that wherever the horizon does schedule the
            # family. A caller cannot skip one of these quietly -- it either
            # passes a real reading or the row does not validate.
            "capability": dict(
                capability or unscheduled_capability_observation(int(stage))
            ),
            "representation": dict(
                representation or unscheduled_representation_observation(int(stage))
            ),
            "seeds": dict(context.seeds),
            "hard_broken": hard_broken,
            "quarantined": quarantined,
            "objective_broken": hard_broken or quarantined,
            "broken": broken,
            "recovery": dict(
                recovery or {"criterion_id": "joint_recovery_1", "recovered": False}
            ),
            "predictor_ineligible_paths": list(PREDICTOR_INELIGIBLE_PATHS),
            "commit_outcome": commit_outcome,
        }
        for key, block in (
            ("probe", probe),
            ("features", features),
            ("cost", cost),
            ("mechanism", mechanism),
            ("serial_labels", serial_labels),
        ):
            if block is not None:
                row[key] = dict(block)

        ok, why = validate_row(row)
        if not ok:
            raise RowContractError(
                f"row for candidate {candidate_id!r} at N={int(stage)} "
                f"failed its contract: {why}"
            )
        return row

    def _base_context(self, context: Any) -> dict[str, Any]:
        payload = context.as_dict()
        payload.pop("seeds", None)
        return payload

    def _selection_context(
        self,
        *,
        draw: Draw,
        stage: Horizon,
        candidate_pool_size: int,
        attempt_index: int,
        probability_chain: tuple[float | None, ...],
        diversity_signature: str | None,
        decision_id: str | None,
    ) -> dict[str, Any]:
        lane: Lane = draw.lane
        return {
            "source": lane.value,
            "selection_policy_id": self._selection_policy_id,
            "selection_reason": lane.value,
            "lane": lane.value,
            "selected_for_horizon": int(stage),
            "candidate_pool_size": int(candidate_pool_size),
            "eligible_pool_size": int(draw.eligible_pool_size),
            "source_quota": int(draw.quota),
            "inclusion_probability": draw.inclusion_probability,
            "cumulative_inclusion_probability": cumulative_probability(
                probability_chain
            ),
            "probability_origin": draw.probability_origin.value,
            "stratum_shortfall": int(draw.shortfall),
            "diversity_signature": diversity_signature,
            "attempt_index": int(attempt_index),
            "predictor_eligible": False,
            "decision_input_horizon": None,
            "decision_id": decision_id,
        }
