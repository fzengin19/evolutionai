"""Every number fixed before the first probe, in one place.

`preregistration.md` is the human-readable record; this module is the same
content as code, so no other module carries a protocol constant inline. A
figure that lives in two places eventually disagrees with itself.

Nothing here may be revised in the light of collected data. A change requires
a new dated pre-registration and a new `PREREGISTRATION_ID`; every row carries
the id it was collected under, so a change is visible in the data rather than
invisible.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .lanes import Lane
from .capture_schedule import ACTIVATION_SAMPLE_ROWS as _ACTIVATION_SAMPLE_ROWS
from .row_contract import Horizon

PREREGISTRATION_ID = "scale1_line_prereg_a"
FROZEN_ON = "2026-08-24"


# --------------------------------------------------------------------------
# Pool and strata (preregistration section 1)
# --------------------------------------------------------------------------

#: Candidates generated per event.
POOL_SIZE = 100

#: Below this the event is flagged `degraded_pool` -- flagged, never skipped.
#: A thin pool is itself information about the generator (protocol H4).
POOL_FLOOR = 60


@dataclass(frozen=True)
class RungPlan:
    """One ranking rung's pre-registered shape."""

    horizon: Horizon
    probed: int
    top: int
    outcome_blind_random: int
    bottom: int

    def quota_for(self, lane: Lane) -> int:
        return {
            Lane.TOP: self.top,
            Lane.OUTCOME_BLIND_RANDOM: self.outcome_blind_random,
            Lane.BOTTOM: self.bottom,
        }[lane]


#: The pre-registered ladder. N400 and N1000 DEVIATE from the historical
#: fraction table on purpose: the formula would leave two unbiased deep
#: observations per event, too few to say anything (protocol section 4.3).
RUNGS: tuple[RungPlan, ...] = (
    RungPlan(Horizon.N50, probed=100, top=100, outcome_blind_random=0, bottom=0),
    RungPlan(Horizon.N125, probed=44, top=24, outcome_blind_random=12, bottom=8),
    RungPlan(Horizon.N400, probed=14, top=6, outcome_blind_random=4, bottom=4),
    RungPlan(Horizon.N1000, probed=6, top=2, outcome_blind_random=2, bottom=2),
)

RUNG_BY_HORIZON: Mapping[Horizon, RungPlan] = MappingProxyType(
    {rung.horizon: rung for rung in RUNGS}
)

#: Fractions used when the pool comes up short. THIS LINE's fractions, not the
#: historical helper's: a shortfall must not silently fall back to the older
#: shape (protocol section 4.3).
SHORTFALL_FRACTIONS: Mapping[Horizon, Mapping[Lane, float]] = MappingProxyType(
    {
        Horizon.N125: MappingProxyType(
            {Lane.TOP: 0.24, Lane.OUTCOME_BLIND_RANDOM: 0.12, Lane.BOTTOM: 0.08}
        ),
        Horizon.N400: MappingProxyType(
            {Lane.TOP: 0.06, Lane.OUTCOME_BLIND_RANDOM: 0.04, Lane.BOTTOM: 0.04}
        ),
    }
)

#: N1000 is fixed rather than fractional, floored at the eligible pool.
FIXED_QUOTA_HORIZONS: frozenset[Horizon] = frozenset({Horizon.N1000})

#: Additive lanes. They never occupy a stratum slot and never displace a top,
#: random or bottom candidate.
RESCUE_QUOTA = 10

#: The rescue lane is TWO-TIER. Every drawn member is probed at the first
#: horizon, and only those meeting the recovery criterion continue to the
#: deepest one. Running only the deep tier would give every drawn member the
#: deep probe regardless of whether it recovered, and the recovery criterion
#: -- the reason this is a lane rather than a deletion -- would decide nothing.
RESCUE_FIRST_HORIZON = Horizon.N125
RESCUE_DEEPEST_HORIZON = Horizon.N400
REFERENCE_HORIZONS: tuple[Horizon, ...] = (Horizon.N50, Horizon.N125, Horizon.N400)
NULL_CANARY_HORIZONS: tuple[Horizon, ...] = (Horizon.N50,)

#: At most this many candidates sharing one attention signature may occupy a
#: single stratum, so one architecture family cannot consume the deep budget.
DIVERSITY_CAP = 6


# --------------------------------------------------------------------------
# Candidate parameter band (preregistration section 1.1)
# --------------------------------------------------------------------------

#: The band is a RATIO of the LIVE model at that event, never of the starting
#: base. Freezing the denominator would shrink late candidates in proportion
#: and confound block size with chain depth.
BAND_MIN_FRACTION = 0.03486488558120296
BAND_MAX_FRACTION = 0.31378397023082666


def candidate_parameter_band(live_parameter_count: int) -> tuple[int, int]:
    """The admissible parameter band against the live model, in parameters."""
    if live_parameter_count < 1:
        raise ValueError(
            f"live parameter count must be positive, got {live_parameter_count}"
        )
    live = int(live_parameter_count)
    return (
        int(BAND_MIN_FRACTION * live),
        int(BAND_MAX_FRACTION * live),
    )


# --------------------------------------------------------------------------
# The fixed reference block (preregistration section 3.1)
# --------------------------------------------------------------------------

REFERENCE_BLOCK_CANDIDATE_ID = "rl_s20260824_3220449c6885ff64"
REFERENCE_BLOCK_ARCHITECTURE_HASH = "3220449c6885ff64"
REFERENCE_BLOCK_DRAW_SEED = 20_260_824
REFERENCE_BLOCK_TRAINABLE_PARAMS = 2_509_263
REFERENCE_BLOCK_DEPTH = 1


# --------------------------------------------------------------------------
# The probe region (preregistration section 4)
# --------------------------------------------------------------------------

#: The last 200M tokens of the training file. WHICH range is arbitrary and is
#: recorded as arbitrary; that it is FIXED is the point (protocol section 8.7).
PROBE_REGION_TOKEN_START = 19_780_000_000
PROBE_REGION_TOKEN_END = 19_980_000_000


# --------------------------------------------------------------------------
# Seeds (preregistration section 5)
# --------------------------------------------------------------------------

BASE_SEED = 20_260_824


def candidate_generator_seed(*, chain_index: int, event_index: int) -> int:
    """Per-event generator seed. Includes the event index, so a re-campaign
    after a rollback draws a DIFFERENT pool rather than repeating the draw."""
    return BASE_SEED + 10_000 * int(chain_index) + int(event_index)


def crn_seed(*, chain_index: int, event_index: int, rung_index: int) -> int:
    """Common-random-number seed for one rung of one event."""
    return (
        candidate_generator_seed(chain_index=chain_index, event_index=event_index)
        + int(rung_index)
    )


# --------------------------------------------------------------------------
# Tour and admission (preregistration section 7)
# --------------------------------------------------------------------------

COMMITTED_GROWTHS_PER_TOUR = 15
CONSECUTIVE_ROLLBACKS_THAT_SEAL_A_TOUR = 3
TOURS_PER_BASE = 4

STALL_WINDOWS = 3
STALL_RATIO = 0.10
GRADIENT_FLOOR_RATIO = 0.01
MINIMUM_WINDOWS_PER_SEGMENT = 4
NO_REFERENCE_GRACE_WINDOWS = 20
REFERENCE_CONFIRMATION_WINDOWS = 2

TRAIN_MICRO_BATCH = 64
TRAIN_ACCUM_STEPS = 2
SEQUENCE_LENGTH = 256
PROBE_MICRO_BATCH = 128
TOKENS_PER_TRAIN_STEP = TRAIN_MICRO_BATCH * TRAIN_ACCUM_STEPS * SEQUENCE_LENGTH

EXTREME_HORIZON_COHORT_SIZE = 4

#: Retention anchors: the first 8 batches of the base checkpoint's persisted
#: validation stream. Monitoring only -- anchors never gate a decision.
ANCHOR_BATCH_COUNT = 8


# --------------------------------------------------------------------------
# Statistics (preregistration section 6)
# --------------------------------------------------------------------------

#: Minimum paired observations, counted in ESS rather than rows, before a
#: cross-horizon transfer claim may be evaluated at all.
SUFFICIENCY_N125_N400_PAIRS = 120
SUFFICIENCY_N400_N1000_PAIRS = 40


# --------------------------------------------------------------------------
# The health gate (preregistration section 8)
# --------------------------------------------------------------------------
#
# These four numbers decide which candidates are eliminated, which are
# quarantined, and which quarantined ones come back. They lived inline in
# `health.py` until 2026-08-25, which contradicted this module's own opening
# promise that no other module carries a protocol constant -- and left the
# thresholds that gate every row outside the pre-registration entirely. A
# threshold that is not pre-registered can be revised in the light of the data
# it produced, which is the one thing pre-registration exists to prevent.

#: The recovery criterion's identity. Travels in every row, so a later change
#: to any of these numbers is visible IN THE DATA rather than only in a diff.
RECOVERY_CRITERION_ID = "joint_recovery_1"

#: Sustained-divergence margin, in nats above the dock-time loss.
DIVERGENCE_MARGIN = 0.05

#: A candidate is dead-gradient if fewer than this fraction of its probe steps
#: show a finite, non-zero island gradient.
ISLAND_ALIVE_FLOOR = 0.90

#: Recovery requires the loss excess to have closed to within this multiple of
#: SPIKE_BOUND. With the bound at 0.50 this is 1.50 nats -- deliberately
#: generous, because rescue asks "did it come back", not "was it never hurt".
EXCESS_MULTIPLE = 3.0

#: Above this excess over the dock-time loss, a candidate is QUARANTINED:
#: excluded from ranking, kept in the data, eligible for rescue.
#:
#: MEASURED, not inherited. The value arrived from the earlier PARALLEL lego
#: work, where a dock genuinely shocked the model. It does not here: the gate
#: initialises at 1e-4, so a docked candidate starts at the base's own loss and
#: every excess afterwards is training-induced. That made the inherited number
#: an open question rather than a safe default.
#:
#: So the noise floor was measured directly, on the real device, at this
#: scale's geometry (dim 192, 7 blocks, the pinned batch), with no growth at
#: all: warm the base for 1,500 steps -- a dock happens at a STALL, not at
#: initialisation -- then record max(loss_t - loss_0) over the next 1,000.
#: Three seeds, run 2026-08-25:
#:
#:     seed 0: 0.1971    seed 1: 0.1993    seed 2: 0.1914
#:
#: So an untouched base wanders up to ~0.20 nats on its own. A bound at or
#: below that would quarantine healthy candidates for ordinary batch-to-batch
#: variation. 0.50 sits at 2.5x the measured floor, and the margin is wanted
#: rather than merely tolerated: a docked candidate carries the ramping gate's
#: variance ON TOP of this, and that part is not measured here.
#:
#: A second reading from the same run: the maximum fell inside the first 50
#: steps for every seed, identically at all four horizons. `max_loss_spike` is
#: therefore an N50 statistic in practice, and deeper rungs add nothing to it.
#:
#: The raw `max_loss_spike` is recorded on every row regardless (H6), so this
#: threshold can be re-examined in analysis without re-collecting anything.
SPIKE_BOUND = 0.50


#: Re-exported from `capture_schedule`, which owns the section 9.6 schedule
#: and therefore its geometry. Named here too because this module is the
#: pre-registration's surface: a constant that governs what is collected must
#: be findable where the constants are read, and it must have exactly ONE
#: definition -- two would be two numbers that can drift.
ACTIVATION_SAMPLE_ROWS = _ACTIVATION_SAMPLE_ROWS


#: How many steps one chunk of the section 6.7 journal carries.
#:
#: 50 because it is the SHORTEST horizon this line probes: no probe is cut
#: into pieces smaller than the smallest thing the line measures. N50 becomes
#: one chunk and N3000 sixty, so a hard kill costs at most 49 steps of a probe
#: that may have run for three thousand.
#:
#: Pre-registered rather than chosen in the writer, for the reason section 9
#: gives about every threshold: a chunk size that lives only in code can be
#: raised after a run has lost data, and raising it does not look like
#: tampering -- it looks like a decision about I/O.
CHUNK_STEPS = 50
