"""The stratified campaign: one growth event, end to end.

Protocol sections 4 and 9.1. This is the ONLY place the line touches the growth
controller's contract. The controller calls `next()` once per growth event;
inside that one call the whole ladder runs and the winner's spec comes back.

The ordering is fixed and is not an optimization decision: **the entire ladder
runs, THEN the winner commits.** Every probe in one event -- top, random,
bottom, rescue, reference, the canary, N1000 and the extreme-horizon stage --
is measured against ONE base state, which is what makes rows within an event
mutually comparable. Committing early and finishing the non-winner strata
against an archived snapshot would be faster, but "faster" is a time argument
and there is no time budget here (H1); it would also first have to prove that a
restored snapshot is not merely byte-equal but semantically equal.

The winner comes from the RANKING RUNGS and only those. The rescue lane, the
reference lane, the canary and the extreme-horizon stage are data-only, by
construction: their membership is chosen for reasons other than being good, and
the extreme-horizon cohort deliberately contains bottom-stratum members.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from . import preregistration as prereg
from .cohort import Cohort, select as select_cohort
from .cost_model import CostModel, as_cost_block
from .growth_moment import growth_moment_block
from .event_log import EventKey, EventLog
from .features import rank_by_raw_drop
from .health import HealthVerdict
from .integrity import IntegrityReport, enforce, halt, validate_event
from .lanes import LANE_PROBABILITY_ORIGIN, Lane
from .ledger import Ledger
from .null_canary import CanaryReading
from .probe_runner import ProbeResult, ProbeRunner, ProbeStatus, rung_index
from .promotion import (
    Attrition,
    PromotionPlan,
    plan_promotion,
    plan_rescue,
    plan_screen,
)
from .row_builder import RowBuilder, RowContractError
from .row_contract import RANKING_RUNGS, Horizon
from .sampling import Draw, cumulative_probability


@dataclass
class RungOutcome:
    """What one rung produced."""

    horizon: Horizon
    plan: PromotionPlan | None
    results: dict[str, ProbeResult] = field(default_factory=dict)
    verdicts: dict[str, HealthVerdict] = field(default_factory=dict)
    ranked: tuple[str, ...] = ()
    shortfall_reason: str | None = None

    @property
    def probed_count(self) -> int:
        return len(self.results)

    def healthy(self) -> tuple[str, ...]:
        return tuple(
            candidate
            for candidate in self.ranked
            if self.verdicts.get(candidate) is not None
            and self.verdicts[candidate].eligible_for_ranking
        )

    def quarantined(self) -> tuple[str, ...]:
        return tuple(
            candidate
            for candidate, verdict in self.verdicts.items()
            if verdict.quarantined
        )


@dataclass
class EventOutcome:
    """One completed growth event."""

    event_index: int
    rungs: list[RungOutcome]
    winner: str | None
    winner_horizon: int | None
    canary: CanaryReading | None
    cohort: Cohort | None
    rescue: Draw | None
    integrity: IntegrityReport
    rows_written: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_index": self.event_index,
            "winner": self.winner,
            "winner_horizon": self.winner_horizon,
            "rungs": [
                {
                    "horizon": int(rung.horizon),
                    "probed": rung.probed_count,
                    "shortfall_reason": rung.shortfall_reason,
                }
                for rung in self.rungs
            ],
            "rows_written": self.rows_written,
            "integrity": self.integrity.as_dict(),
        }


class StratifiedCampaign:
    """A `LegoRecipe`: the controller calls it once per growth event.

    Deliberately NOT a subclass of anything in the library at import time --
    the caller adapts it to the `LegoRecipe` ABC in the composition root, so
    this module stays testable without a device and without the engine.

    Args:
        generate: draws the event's candidate pool. Takes the seed and the
            live parameter band and returns `(candidate_id, spec, signature)`
            triples in GENERATION ORDER, which is what the tie-break depends
            on.
        runner: the probe runner.
        row_builder: builds and validates one row.
        candidate_ledger / event_log: the durable streams.
        live_parameter_count: reads the LIVE model, so the band is recomputed
            every event and means the same thing at event 15 as at event 1.
        anchor_observation: scores the fixed retention suite for one candidate
            at one horizon. REQUIRED, not optional: the row contract refuses a
            row that leaves a scheduled horizon's anchor suite unmeasured, and
            it is right to -- a collection that silently skipped retention
            would look complete and be missing a whole recorded family.
        analytic_cost: the section 5.D cost model of one candidate SPEC. Also
            required, and for a different reason from the rest: it needs no
            device and no probe, so it is the one cost signal that exists
            before a step is spent -- and it is therefore the one signal a
            candidate that never constructed can still carry. Reading the
            spec's shape is library knowledge, which is why it arrives as a
            callable rather than being computed here.
        reference_probe / canary_probe: the constant instruments.
        run_directory: where an integrity halt writes its marker.
        growth_moment: reads the section 6.5 block for THIS event -- the
            trigger's own input window, the segment trajectories, the
            optimizer moments. Called once when the event opens, before any
            probing, because two of the three are destroyed by the growth
            itself. Absent, the event records that no admission rule reported
            an observation, which is the truth while `admission` is unwritten
            and is a different row from one that reports nothing.
    """

    def __init__(
        self,
        *,
        generate: Callable[..., Sequence[tuple[str, Any, str]]],
        runner: ProbeRunner,
        row_builder: RowBuilder,
        candidate_ledger: Ledger,
        event_log: EventLog,
        live_parameter_count: Callable[[], int],
        anchor_observation: Callable[..., Mapping[str, Any]],
        analytic_cost: Callable[[Any], CostModel],
        chain_index: Callable[[], int],
        tour_index: int,
        run_directory: Any,
        spike_bound: float = prereg.SPIKE_BOUND,
        reference_probe: Callable[..., Sequence[ProbeResult]] | None = None,
        canary_probe: Callable[..., CanaryReading] | None = None,
        extreme_horizon_event: int | None = None,
        growth_moment: Callable[[], Mapping[str, Any]] | None = None,
    ) -> None:
        self._generate = generate
        self._runner = runner
        self._row_builder = row_builder
        self._candidate_ledger = candidate_ledger
        self._event_log = event_log
        self._live_parameter_count = live_parameter_count
        self._anchor_observation = anchor_observation
        self._analytic_cost = analytic_cost
        self._chain_index = chain_index
        self._growth_moment = growth_moment
        #: The section 6.5 block of the event currently running. Set when the
        #: event opens and read by every row it writes, so all of them carry
        #: the same references to the same stored trajectories.
        self._event_growth_moment: Mapping[str, Any] | None = None
        self._tour_index = int(tour_index)
        self._run_directory = run_directory
        self._spike_bound = float(spike_bound)
        self._reference_probe = reference_probe
        self._canary_probe = canary_probe
        self._extreme_horizon_event = extreme_horizon_event
        self._current_event_index = 0
        self._event_index = 0
        self.outcomes: list[EventOutcome] = []

    # -- the controller's seam ------------------------------------------

    def next(self) -> Any:
        """Run one event's full ladder and return the winner's spec."""
        outcome, specs = self.run_event()
        if outcome.winner is None:
            # Defensive: `validate_event` should already have halted. But a
            # bare raise here would be caught by the growth controller and
            # recorded as a rollback, so if the validator ever DOES let this
            # through, the run would continue past a broken instrument -- the
            # exact failure the halt discipline exists to prevent. A defensive
            # check that fails silently is worse than none, because it reads
            # like protection.
            halt(
                run_directory=self._run_directory,
                report=IntegrityReport(
                    problems=[
                        f"event {outcome.event_index} produced no winner and "
                        "the event validator did not catch it"
                    ]
                ),
                event_index=int(outcome.event_index),
                detail="no winner reached the recipe's return",
            )
        return specs[outcome.winner]

    # -- the event ------------------------------------------------------

    def run_event(self) -> tuple[EventOutcome, dict[str, Any]]:
        event_index = self._event_index
        self._event_index += 1
        # The counter above already points at the NEXT event, so anything that
        # reports "which event am I in" must read this instead of the counter.
        self._current_event_index = event_index
        chain_index = int(self._chain_index())

        seed = prereg.candidate_generator_seed(
            chain_index=chain_index, event_index=event_index
        )
        band = prereg.candidate_parameter_band(int(self._live_parameter_count()))
        pool = list(self._generate(seed=seed, parameter_band=band))
        specs = {candidate_id: spec for candidate_id, spec, _ in pool}
        signatures = {candidate_id: signature for candidate_id, _, signature in pool}

        key = EventKey(
            tour_index=self._tour_index,
            chain_index=chain_index,
            event_index=event_index,
            attempt_index=self._event_log.next_attempt_index(
                tour_index=self._tour_index,
                chain_index=chain_index,
                event_index=event_index,
            ),
        )
        growth_moment = self._growth_moment_block()
        # Read ONCE and reused for every row of this event. Reading it per row
        # would let the trajectories move underneath the candidates that are
        # supposed to share them -- the same class of staleness `chain_context`
        # was built to make impossible, inverted.
        self._event_growth_moment = growth_moment
        opening_row = self._event_log.open_event(
            key=key,
            # What the rule CONSUMED and COMPUTED, not its name and a
            # constant. The old value was identical on every event of every
            # tour and carried no measurement at all.
            growth_moment=growth_moment,
            chain_context={"parameter_band": list(band)},
            candidate_pool_size=len(pool),
            seeds={"candidate_generator": seed},
        )

        rungs: list[RungOutcome] = []
        rows_written = 0
        probability_chain: dict[str, list[float | None]] = {
            candidate_id: [] for candidate_id in specs
        }
        carried: tuple[str, ...] = tuple(specs)

        for horizon in RANKING_RUNGS:
            outcome = self._run_rung(
                horizon=horizon,
                chain_index=chain_index,
                event_index=event_index,
                carried=carried,
                specs=specs,
                signatures=signatures,
                pool_size=len(pool),
                previous=rungs[-1] if rungs else None,
                probability_chain=probability_chain,
                attempt_index=key.attempt_index,
            )
            rungs.append(outcome)
            rows_written += outcome.probed_count
            carried = outcome.healthy()
            if not carried:
                # Under H1 the only legitimate reason a deeper rung does not
                # run is an empty eligible pool, and it must be recorded
                # explicitly rather than inferred from a missing row.
                for remaining in RANKING_RUNGS[len(rungs):]:
                    rungs.append(
                        RungOutcome(
                            horizon=remaining,
                            plan=None,
                            shortfall_reason="empty_eligible_pool",
                        )
                    )
                break

        winner, winner_horizon = self._decide_winner(rungs)
        canary = self._canary_probe(event_index=event_index) if self._canary_probe else None
        rescue, rescue_rows = self._run_rescue(
            rungs=rungs,
            seed=seed,
            chain_index=chain_index,
            event_index=event_index,
            specs=specs,
            signatures=signatures,
            pool_size=len(pool),
            attempt_index=key.attempt_index,
            probability_chain=probability_chain,
        )
        rows_written += rescue_rows
        cohort, cohort_rows = self._run_extreme_horizon(
            event_index=event_index,
            rungs=rungs,
            seed=seed,
            chain_index=chain_index,
            specs=specs,
            signatures=signatures,
            pool_size=len(pool),
            attempt_index=key.attempt_index,
            probability_chain=probability_chain,
        )
        rows_written += cohort_rows

        report = validate_event(
            candidate_rows=list(self._candidate_ledger.read_all()),
            # The opening row, read back rather than assumed. It was written
            # and never checked, so a growth-moment block that went missing
            # would have been invisible for the whole tour.
            opening_row=opening_row,
            event_row={
                "winner": winner,
                "winner_horizon": winner_horizon,
                "commit_outcome": "pending",
            },
            executed_rungs={int(r.horizon): r.probed_count for r in rungs},
            rung_shortfalls={
                int(r.horizon): r.shortfall_reason
                for r in rungs
                if r.shortfall_reason
            },
            canary=canary.as_event_block() if canary else None,
        )

        event_outcome = EventOutcome(
            event_index=event_index,
            rungs=rungs,
            winner=winner,
            winner_horizon=winner_horizon,
            canary=canary,
            cohort=cohort,
            rescue=rescue,
            integrity=report,
            rows_written=rows_written,
        )
        self.outcomes.append(event_outcome)

        self._event_log.close_event(
            key=key,
            promotion=[r.plan.as_event_block() for r in rungs if r.plan],
            rescue={"members": list(rescue.members)} if rescue else None,
            reference=[],
            null_canary=canary.as_event_block() if canary else None,
            extreme_horizon=cohort.as_event_block() if cohort else None,
            winner=winner,
            winner_horizon=winner_horizon,
            # The controller's gate decides this; the campaign records what it
            # knows now and the round loop updates it after the commit.
            commit_outcome="pending",
        )

        # Written to the log FIRST, then enforced -- a failed event is one of
        # the most informative records the factory can produce, and losing it
        # to the exception that reports it would be a poor trade.
        enforce(
            run_directory=self._run_directory,
            report=report,
            event_index=event_index,
        )
        return event_outcome, specs

    # -- one rung --------------------------------------------------------

    def _run_rung(
        self,
        *,
        horizon: Horizon,
        chain_index: int,
        event_index: int,
        carried: Sequence[str],
        specs: Mapping[str, Any],
        signatures: Mapping[str, str],
        pool_size: int,
        previous: RungOutcome | None,
        probability_chain: dict[str, list[float | None]],
        attempt_index: int,
    ) -> RungOutcome:
        crn = prereg.crn_seed(
            chain_index=chain_index,
            event_index=event_index,
            rung_index=rung_index(int(horizon), [int(r) for r in RANKING_RUNGS]),
        )

        if horizon is Horizon.N50:
            # The screen probes everyone. It is NOT a ranked selection with a
            # large quota: that would apply the diversity cap, which exists to
            # protect the deep-label budget and would here silently drop most
            # of a pool that shares a signature.
            plan = plan_screen(
                candidates=list(carried), candidate_pool_size=pool_size
            )
            members = tuple(carried)
        else:
            assert previous is not None
            # `previous.healthy()`, NOT `previous.ranked`. The ranking puts
            # unmeasurable candidates LAST, and the bottom stratum takes the
            # tail of it -- so passing the raw ranking fills the bottom quota
            # with the candidates that could not be built or were quarantined,
            # at every deep horizon, forever.
            #
            # The cost is not the wasted probe (an unbuildable block fails to
            # dock in microseconds). It is that the bottom stratum exists to
            # teach a predictor what a BAD BUT REAL block looks like, and those
            # rows carry no series at all: the quota is spent, the event closes
            # clean, and the stratum's whole reason for existing is gone. A
            # construct failure is already fully recorded by its N50 row;
            # repeating it at three deeper horizons adds nothing and displaces
            # what would have been evidence.
            plan = plan_promotion(
                horizon=horizon,
                ranked=list(previous.healthy()),
                eligible_for_blind_draw=list(carried),
                signatures=signatures,
                seed=crn,
                candidate_pool_size=pool_size,
                attrition=[
                    Attrition(candidate_id=candidate, reason="quarantined")
                    for candidate in previous.quarantined()
                ],
            )
            members = plan.promoted

        outcome = RungOutcome(horizon=horizon, plan=plan)
        scored: list[tuple[str, float | None]] = []

        for candidate_id in members:
            result = self._runner.probe(
                candidate_id=candidate_id,
                spec=specs[candidate_id],
                horizon=int(horizon),
                crn_seed=crn,
                tokens_per_step=prereg.TOKENS_PER_TRAIN_STEP,
            )
            outcome.results[candidate_id] = result
            verdict = result.health(spike_bound=self._spike_bound)
            outcome.verdicts[candidate_id] = verdict

            features = result.features()
            draw = plan.draw_for(candidate_id)
            if draw is None:
                # Every probed candidate must belong to a recorded draw, or its
                # row could not state what population it came from.
                #
                # Raised through `halt`, NOT as a bare exception. The growth
                # controller wraps the recipe in a broad `except Exception`
                # and turns whatever it catches into a rollback, so a bare
                # raise here would be read as "this candidate did not work
                # out" and the run would carry on with a broken instrument.
                # `halt` writes the marker and touches the stop sentinel FIRST,
                # so the run stops at the next round boundary regardless of
                # what the controller does with the exception.
                halt(
                    run_directory=self._run_directory,
                    report=IntegrityReport(
                        problems=[
                            f"candidate {candidate_id} was probed at "
                            f"N={int(horizon)} without belonging to any "
                            "recorded draw"
                        ]
                    ),
                    event_index=int(event_index),
                    detail="a probed candidate had no recorded draw",
                )
            probability_chain[candidate_id].append(draw.inclusion_probability)

            row = self._build_row(
                candidate_id=candidate_id,
                genome=_genome_of(specs[candidate_id], candidate_id, signatures),
                horizon=horizon,
                draw=draw,
                candidate_pool_size=pool_size,
                attempt_index=attempt_index,
                probe=result.as_probe_block(),
                features=features,
                anchor_observation=self._anchor_observation(
                    candidate_id=candidate_id,
                    horizon=int(horizon),
                    diverged=verdict.flags.get("diverge", False),
                ),
                cost=self._cost_block(specs[candidate_id], result),
                capability=result.capability,
                representation=result.representation,
                health=verdict.as_row_blocks(),
                recovery=result.recovery(
                    spike_bound=self._spike_bound
                ).as_row_block(),
                probability_chain=tuple(probability_chain[candidate_id]),
                diversity_signature=signatures.get(candidate_id),
            )
            self._candidate_ledger.append(row)
            scored.append(
                (candidate_id, features.get("loss_drop_vs_base_last_window"))
            )

        outcome.ranked = rank_by_raw_drop(scored)
        return outcome

    # -- the additive lanes ----------------------------------------------

    def _growth_moment_block(self) -> dict[str, Any]:
        """The section 6.5 block, read once as the event opens.

        Once, and here, because two of its three parts are destroyed by the
        growth it describes: the segment trajectories end at this moment and
        the optimizer state is about to change. Read after the probing and
        they would describe a different chain.
        """
        if self._growth_moment is None:
            return growth_moment_block(
                trigger=None,
                history=None,
                optimizer_moments=None,
                trigger_reason=(
                    "no growth-moment reader was injected into the campaign"
                ),
            )
        try:
            return dict(self._growth_moment())
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            return growth_moment_block(
                trigger=None,
                history=None,
                optimizer_moments=None,
                trigger_reason=(
                    f"the growth-moment reader failed: {type(exc).__name__}: {exc}"
                ),
            )

    def _cost_block(self, spec: Any, result: ProbeResult) -> dict[str, Any]:
        """The whole section 5.D block: the model, and what it actually cost.

        Assembled here rather than in the probe runner because half of it does
        not come from the probe at all. The analytic half is read off the SPEC,
        so it is present on every row this line writes -- including the row of
        a candidate the generator produced and nothing could build, where it is
        the only cost fact there is.
        """
        return as_cost_block(
            analytic=self._analytic_cost(spec),
            measured=result.cost or None,
            memory=result.memory,
            memory_trace=result.memory_trace,
            reason=(
                result.detail
                or f"the probe produced no measured cost ({result.probe_status})"
            ),
        )

    def _build_row(self, **fields: Any) -> dict[str, Any]:
        """Build one row, halting the run if it fails its own contract.

        `RowContractError` is raised for a malformed ROW -- an inconsistency
        in the record rather than a fact about the run (protocol section
        4.12). `RowBuilder`'s own docstring says the live caller must write
        the halt marker before letting it propagate, and until now no caller
        did: every probed candidate's row goes through here, so a contract
        failure became a rollback and the run carried on writing rows from
        the same broken builder.
        """
        try:
            # Stamped here rather than at every call site. Thirty call
            # sites is thirty chances to forget one, and a row that forgot
            # would validate -- it would simply carry an unobserved block and
            # look like an event whose admission rule was not wired.
            fields.setdefault("growth_moment", self._event_growth_moment)
            return self._row_builder.build(**fields)
        except RowContractError as exc:
            halt(
                run_directory=self._run_directory,
                report=IntegrityReport(problems=[str(exc)]),
                event_index=int(self._current_event_index),
                detail="a row failed the row contract",
            )
            raise  # unreachable; `halt` always raises

    def _probe_additive(
        self,
        *,
        candidate_id: str,
        draw: Draw,
        horizon: Horizon,
        crn: int,
        specs: Mapping[str, Any],
        signatures: Mapping[str, str],
        pool_size: int,
        attempt_index: int,
        probability_chain: Mapping[str, list[float | None]],
    ) -> Any:
        """Probe one member of an additive lane and write its row.

        The additive lanes -- rescue and the extreme-horizon stage -- used to
        be PLANNED and never RUN: the code chose the members, recorded who they
        were, and stopped. A tour then completed looking entirely healthy while
        producing not one row of the evidence those lanes exist to collect.
        They probe through this one path so the omission cannot come back in
        only one of them.
        """
        result = self._runner.probe(
            candidate_id=candidate_id,
            spec=specs[candidate_id],
            horizon=int(horizon),
            crn_seed=crn,
            tokens_per_step=prereg.TOKENS_PER_TRAIN_STEP,
        )
        verdict = result.health(spike_bound=self._spike_bound)
        chain = tuple(probability_chain.get(candidate_id, ()))
        row = self._build_row(
            candidate_id=candidate_id,
            genome=_genome_of(specs[candidate_id], candidate_id, signatures),
            horizon=horizon,
            draw=draw,
            candidate_pool_size=pool_size,
            attempt_index=attempt_index,
            probe=result.as_probe_block(),
            features=result.features(),
            anchor_observation=self._anchor_observation(
                candidate_id=candidate_id,
                horizon=int(horizon),
                diverged=verdict.flags.get("diverge", False),
            ),
            cost=self._cost_block(specs[candidate_id], result),
            capability=result.capability,
            representation=result.representation,
            health=verdict.as_row_blocks(),
            recovery=result.recovery(spike_bound=self._spike_bound).as_row_block(),
            probability_chain=chain + (draw.inclusion_probability,),
            diversity_signature=signatures.get(candidate_id),
        )
        self._candidate_ledger.append(row)
        return result

    def _run_rescue(
        self,
        *,
        rungs: Sequence[RungOutcome],
        seed: int,
        chain_index: int,
        event_index: int,
        specs: Mapping[str, Any],
        signatures: Mapping[str, str],
        pool_size: int,
        attempt_index: int,
        probability_chain: Mapping[str, list[float | None]],
    ) -> tuple[Draw | None, int]:
        """Quarantined candidates get a second look, in TWO tiers.

        The pre-registration is explicit: at most 10 drawn at N125, and then
        N400 for those meeting the recovery criterion -- never N1000. Only the
        second tier was implemented, which quietly turned the lane's own
        question into a different one. The first tier asks "did the shock
        pass?"; the second asks "and did the candidate then go on to do
        something?". Running only the second gives every drawn member the deep
        probe regardless of whether it recovered, so the recovery criterion --
        the whole reason the lane is a lane and not a deletion -- decides
        nothing.

        Both tiers are ADDITIVE: rescue rows never displace a ranked slot.
        """
        quarantined: list[str] = []
        for rung in rungs:
            for candidate in rung.quarantined():
                if candidate not in quarantined:
                    quarantined.append(candidate)
        if not quarantined:
            return None, 0
        draw = plan_rescue(
            quarantined=quarantined, quota=prereg.RESCUE_QUOTA, seed=seed
        )
        crn = prereg.crn_seed(
            chain_index=chain_index,
            event_index=event_index,
            rung_index=len(RANKING_RUNGS),
        )
        written = 0
        recovered: list[str] = []
        for candidate_id in draw.members:
            result = self._probe_additive(
                candidate_id=candidate_id,
                draw=draw,
                horizon=prereg.RESCUE_FIRST_HORIZON,
                crn=crn,
                specs=specs,
                signatures=signatures,
                pool_size=pool_size,
                attempt_index=attempt_index,
                probability_chain=probability_chain,
            )
            written += 1
            if result.recovery(spike_bound=self._spike_bound).recovered:
                recovered.append(candidate_id)

        # Tier two: only those that met the criterion, and never at N1000.
        for candidate_id in recovered:
            self._probe_additive(
                candidate_id=candidate_id,
                draw=draw,
                horizon=prereg.RESCUE_DEEPEST_HORIZON,
                crn=crn,
                specs=specs,
                signatures=signatures,
                pool_size=pool_size,
                attempt_index=attempt_index,
                probability_chain=probability_chain,
            )
            written += 1
        return draw, written

    def _run_extreme_horizon(
        self,
        *,
        event_index: int,
        rungs: Sequence[RungOutcome],
        seed: int,
        chain_index: int,
        specs: Mapping[str, Any],
        signatures: Mapping[str, str],
        pool_size: int,
        attempt_index: int,
        probability_chain: Mapping[str, list[float | None]],
    ) -> tuple[Cohort | None, int]:
        """The stage runs inside its DESIGNATED event only, and is never
        relocated: relocating it would make its depth a function of how the
        tour ended, which is the outcome-dependent selection the seeded draw
        exists to avoid."""
        if self._extreme_horizon_event is None:
            return None, 0
        if int(event_index) != int(self._extreme_horizon_event):
            return None, 0
        deepest = next(
            (r for r in reversed(rungs) if r.horizon is Horizon.N1000 and r.results),
            None,
        )
        if deepest is None:
            return None, 0
        survivors = [
            {
                "candidate_id": candidate_id,
                "probe": {
                    "probe_status": result.probe_status,
                    "steps_requested": result.steps_requested,
                },
                "features": result.features(),
            }
            for candidate_id, result in deepest.results.items()
        ]
        cohort = select_cohort(
            event_index=event_index, survivors=survivors, seed=seed
        )

        # Selecting the cohort is not the stage. The stage is the 3,000-step
        # probe: a FRESH one from the base, on the same footing as every other
        # rung, run BEFORE the winner commits so it is measured against the
        # base state this event actually had.
        crn = prereg.crn_seed(
            chain_index=chain_index,
            event_index=event_index,
            rung_index=len(RANKING_RUNGS) + 1,
        )
        written = 0
        for member in cohort.members:
            draw = Draw(
                lane=Lane.EXTREME_HORIZON,
                members=(member.candidate_id,),
                eligible_pool_size=member.stratum_size,
                quota=1,
                inclusion_probability=member.inclusion_probability,
                probability_origin=LANE_PROBABILITY_ORIGIN[Lane.EXTREME_HORIZON],
                shortfall=0,
            )
            self._probe_additive(
                candidate_id=member.candidate_id,
                draw=draw,
                horizon=Horizon.N3000,
                crn=crn,
                specs=specs,
                signatures=signatures,
                pool_size=pool_size,
                attempt_index=attempt_index,
                probability_chain=probability_chain,
            )
            written += 1
        return cohort, written

    # -- the winner -------------------------------------------------------

    @staticmethod
    def _decide_winner(rungs: Sequence[RungOutcome]) -> tuple[str | None, int | None]:
        """`top[0]` of the deepest completed RANKING rung.

        Only the ranking rungs are considered. The extreme-horizon stage would
        otherwise be "the deepest completed horizon" and would let a candidate
        chosen FOR being bad win the event.
        """
        for rung in reversed(list(rungs)):
            if rung.horizon not in RANKING_RUNGS:
                continue
            healthy = rung.healthy()
            if healthy:
                return healthy[0], int(rung.horizon)
        return None, None


def _genome_of(
    spec: Any, candidate_id: str, signatures: Mapping[str, str]
) -> dict[str, Any]:
    """The genome block, taken from the spec the generator produced."""
    layers = getattr(spec, "layers", None)
    if layers is None and isinstance(spec, Mapping):
        layers = spec.get("layers")
    return {
        "architecture_hash": str(
            getattr(spec, "architecture_hash", None)
            or (spec.get("architecture_hash") if isinstance(spec, Mapping) else None)
            or candidate_id
        ),
        "spec_hash": str(candidate_id),
        "layers": list(layers) if layers else [{"signature": signatures.get(candidate_id)}],
        "attention_signature": signatures.get(candidate_id),
    }
