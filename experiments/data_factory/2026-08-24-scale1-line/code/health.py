"""Health verdicts and the rescue criterion.

Protocol section 4.5. The severity split is load-bearing and is the reason
this is a module rather than a boolean:

* **HARD** eliminates the candidate. Construct failure, identity failure,
  sustained divergence, dead gradient, non-finite loss.
* **QUARANTINE** excludes from RANKED selection but does not delete. The
  candidate stays eligible for the rescue lane, which is the only source of
  shock-then-recover labels in the whole dataset.

Collapsing the two would destroy a class of evidence no other lane reaches,
which is exactly why the rescue lane was kept against a council's advice.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

#: The pre-registered recovery criterion. All four conditions, never loss
#: alone. The id travels in every row so a later change is visible in the data.
RECOVERY_CRITERION_ID = "joint_recovery_1"

#: Sustained-divergence margin (protocol section 4.5).
DIVERGENCE_MARGIN = 0.05

#: A candidate is dead-gradient if fewer than this fraction of its steps show
#: a finite, non-zero island gradient.
ISLAND_ALIVE_FLOOR = 0.90

#: Recovery requires the loss excess to have closed to within this multiple of
#: the spike bound.
EXCESS_MULTIPLE = 3.0


@dataclass(frozen=True)
class HealthVerdict:
    """One candidate's health at one horizon."""

    hard_broken: bool
    quarantined: bool
    flags: dict[str, bool] = field(default_factory=dict)
    reason: str = ""

    @property
    def objective_broken(self) -> bool:
        return self.hard_broken or self.quarantined

    @property
    def eligible_for_ranking(self) -> bool:
        """Only a clean candidate may be ranked.

        Quarantined candidates are excluded from ranked selection but stay in
        the record and stay eligible for rescue.
        """
        return not self.objective_broken

    def as_row_blocks(self) -> dict[str, object]:
        """The health fields as the row contract expects them."""
        broken = {
            "construct_fail": False,
            "identity_fail": False,
            "diverge": False,
            "dead_gradient": False,
            "loss_spike": False,
            "gate_delta_shock": False,
        }
        broken.update({key: bool(value) for key, value in self.flags.items()})
        return {
            "hard_broken": bool(self.hard_broken),
            "quarantined": bool(self.quarantined),
            "objective_broken": bool(self.objective_broken),
            "broken": broken,
        }


def assess(
    *,
    constructed: bool,
    identity_preserved: bool,
    loss_series: Sequence[float],
    dock_time_loss: float,
    island_alive_ratio: float,
    max_loss_spike: float,
    spike_bound: float,
    gate_delta_shock: bool = False,
) -> HealthVerdict:
    """Classify one probed candidate.

    Args:
        constructed: did the block build at all.
        identity_preserved: did the function-preserving dock hold at gate zero.
        loss_series: the candidate's per-step loss.
        dock_time_loss: the loss at the moment of docking -- the level the
            candidate must return to before it counts as recovered.
        island_alive_ratio: fraction of steps with a finite island gradient.
        max_loss_spike: the largest excursion above the dock-time loss.
        spike_bound: the pre-registered spike bound this event is judged
            against.
        gate_delta_shock: did the gate move discontinuously.
    """
    flags: dict[str, bool] = {}

    if not constructed:
        flags["construct_fail"] = True
        return HealthVerdict(True, False, flags, "the block failed to construct")
    if not identity_preserved:
        flags["identity_fail"] = True
        return HealthVerdict(
            True, False, flags, "the dock was not function-preserving at gate zero"
        )

    series = [float(value) for value in loss_series]
    if not series or any(not math.isfinite(value) for value in series):
        flags["diverge"] = True
        return HealthVerdict(True, False, flags, "the loss series is not finite")

    if _sustained_divergence(series, dock_time_loss):
        flags["diverge"] = True
        return HealthVerdict(
            True, False, flags, "the loss diverged and stayed above the margin"
        )

    if float(island_alive_ratio) < ISLAND_ALIVE_FLOOR:
        flags["dead_gradient"] = True
        return HealthVerdict(
            True,
            False,
            flags,
            f"island gradient alive in {island_alive_ratio:.2f} of steps, "
            f"below the {ISLAND_ALIVE_FLOOR} floor",
        )

    spiked = float(max_loss_spike) > float(spike_bound)
    if spiked:
        flags["loss_spike"] = True
    if gate_delta_shock:
        flags["gate_delta_shock"] = True
    if spiked or gate_delta_shock:
        return HealthVerdict(
            False,
            True,
            flags,
            "shocked but not broken -- excluded from ranking, eligible for rescue",
        )

    return HealthVerdict(False, False, flags, "")


def _sustained_divergence(series: Sequence[float], dock_time_loss: float) -> bool:
    """Divergence is a SUSTAINED excess, not a single bad step.

    The tail is the last third of the probe, which is the same window the raw
    drop is measured over, so a candidate cannot be called diverged on a
    stretch that the ranking never looked at.
    """
    window = max(1, len(series) // 3)
    tail = list(series)[-window:]
    return all(value > float(dock_time_loss) + DIVERGENCE_MARGIN for value in tail)


@dataclass(frozen=True)
class RecoveryVerdict:
    criterion_id: str
    recovered: bool
    conditions: dict[str, bool]

    def as_row_block(self) -> dict[str, object]:
        return {
            "criterion_id": self.criterion_id,
            "recovered": bool(self.recovered),
            "conditions": dict(self.conditions),
        }


def assess_recovery(
    *,
    verdict: HealthVerdict,
    final_loss: float,
    dock_time_loss: float,
    max_loss_spike: float,
    spike_bound: float,
    island_alive_ratio: float,
) -> RecoveryVerdict:
    """The four-part rescue criterion. Never loss alone.

    A quarantined candidate continues to a deeper horizon only if ALL of these
    hold: no hard flag; the loss excess has closed to within `EXCESS_MULTIPLE`
    times the spike bound; the loss has returned to its dock-time value; and
    the island is alive.
    """
    conditions = {
        "no_hard_flag": not verdict.hard_broken,
        "excess_closed": float(max_loss_spike)
        <= EXCESS_MULTIPLE * float(spike_bound),
        "loss_returned": float(final_loss) <= float(dock_time_loss),
        "island_alive": float(island_alive_ratio) >= ISLAND_ALIVE_FLOOR,
    }
    return RecoveryVerdict(
        criterion_id=RECOVERY_CRITERION_ID,
        recovered=all(conditions.values()),
        conditions=conditions,
    )
