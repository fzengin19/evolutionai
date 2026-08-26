"""What the growth moment leaves behind (protocol section 6.5).

`ChainContext` says WHERE in the chain's life a candidate was tried: counters,
a parameter count, the last validation loss. It cannot say what learning
REGIME it was tried in, and that is the question an analyst will actually ask.
A candidate docked onto a chain that had been flat for twelve windows is not
the same experiment as one docked onto a chain still improving, and today the
two rows are indistinguishable.

Three things are kept here, all per-EVENT: the hundred candidates of one event
share one chain history, one trigger window and one optimizer state. Stored
once and referenced by hash from every row -- the same economy the base gets
from being referenced by checkpoint hash rather than copied.

The boundary is the growth moment. What happens after the commit belongs to
section 5.G and is deliberately not here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .row_contract import MeasurementStatus

#: What the store files these under.
TRAJECTORY_SCHEMA_ID = "growth_moment/segment_trajectories"
OPTIMIZER_SCHEMA_ID = "growth_moment/optimizer_moments"

#: The sub-verdicts section 6.5 requires a trigger to report separately. A
#: single boolean cannot distinguish "the loss stalled and the gradient is
#: alive" from "the loss stalled because the gradient died", and those are
#: opposite findings that would produce the same row.
TRIGGER_VERDICTS: tuple[str, ...] = ("stalled", "gradient_healthy", "fired")


@dataclass(frozen=True)
class TriggerObservation:
    """What the admission rule CONSUMED and COMPUTED, not just what it said.

    The event row used to carry the rule's name and a constant from the
    pre-registration -- identical on every event of every tour, and containing
    no measurement at all. This carries the inputs, so the statistic stays
    derivable offline: section 6.1's rule applied to a decision instead of to
    a tensor.

    It must be produced BY whatever makes the decision. A reconstruction
    assembled beside the decision path can drift from it, and then the row
    records a decision that did not happen -- which is worse than recording
    nothing, because the reader cannot tell.

    Args:
        rule_id: which rule decided, by name. Two rules producing the same
            fields would otherwise be indistinguishable in the data.
        window_drops: the per-window loss drops the rule read, in order.
        confirmed_reference: the reference drop the ratio was taken against,
            or `None` when no positive reference had been confirmed yet.
        stall_ratio: the computed ratio, or `None` when there was no
            reference to divide by. Never zero for "could not compute": a
            ratio of zero is the strongest stall evidence there is.
        gradient_rms: the gradient statistics the health conjunct read.
        gradient_floor: what those were tested against.
        verdicts: one boolean per name in `TRIGGER_VERDICTS`, plus any
            rule-specific extras.
        grace_path: whether the fire came through the no-reference grace. A
            fire that reached the row through grace must be distinguishable
            from one that did not.
        thresholds: the pre-registered constants this call actually used,
            copied from the pre-registration and recorded beside the reading.
            A threshold that is only in the code is a threshold that can move.
    """

    rule_id: str
    window_drops: tuple[float, ...]
    confirmed_reference: float | None
    stall_ratio: float | None
    gradient_rms: tuple[float, ...]
    gradient_floor: float | None
    verdicts: Mapping[str, bool]
    grace_path: bool = False
    thresholds: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [name for name in TRIGGER_VERDICTS if name not in self.verdicts]
        if missing:
            raise ValueError(
                f"a trigger observation must report {missing} separately; a "
                "single verdict cannot tell a stall with a live gradient from "
                "a stall caused by a dead one, and those are opposite findings"
            )

    def as_row_value(self) -> dict[str, Any]:
        return {
            "status": MeasurementStatus.MEASURED.value,
            "reason": "",
            "rule_id": str(self.rule_id),
            "window_drops": [float(value) for value in self.window_drops],
            "confirmed_reference": _optional_float(self.confirmed_reference),
            "stall_ratio": _optional_float(self.stall_ratio),
            "gradient_rms": [float(value) for value in self.gradient_rms],
            "gradient_floor": _optional_float(self.gradient_floor),
            "verdicts": {str(k): bool(v) for k, v in self.verdicts.items()},
            "grace_path": bool(self.grace_path),
            "thresholds": {str(k): float(v) for k, v in self.thresholds.items()},
        }


def unobserved_trigger(reason: str) -> dict[str, Any]:
    """What the row carries when no trigger observation was produced.

    Named rather than left to a caller's empty dict: an absent observation and
    an observation of nothing are different findings, and only one of them
    means the admission rule was not wired.
    """
    return {
        "status": MeasurementStatus.NOT_MEASURABLE.value,
        "reason": str(reason),
        "rule_id": "",
        "window_drops": [],
        "confirmed_reference": None,
        "stall_ratio": None,
        "gradient_rms": [],
        "gradient_floor": None,
        "verdicts": {},
        "grace_path": False,
        "thresholds": {},
    }


@dataclass(frozen=True)
class SegmentHistory:
    """The trajectories of the current segment, verbatim.

    Since the last commit, which is the boundary section 8.1 already uses when
    it says "minimum 4 windows per segment" -- not a third boundary invented
    here. Verbatim rather than summarised because the shape of the approach to
    a plateau is exactly what a summary destroys.
    """

    train_loss: tuple[float, ...]
    train_steps: tuple[int, ...]
    validation_loss: tuple[float, ...]
    validation_steps: tuple[int, ...]
    segment_index: int

    def as_payload(self) -> dict[str, Any]:
        return {
            "segment_index": int(self.segment_index),
            "train_loss": [float(v) for v in self.train_loss],
            "validation_loss": [float(v) for v in self.validation_loss],
            # EVERY series here carries its own step indices. Validation is
            # not evaluated every step and rounds are not steps, so a bare
            # list of losses cannot be aligned to anything afterwards -- and a
            # cadence left to the writer is a cadence that has to be paired by
            # guess later. Naming that for the validation curve and leaving it
            # open for the train curve would be the same defect readmitted
            # through the other series.
            "train_steps": [int(v) for v in self.train_steps],
            "validation_steps": [int(v) for v in self.validation_steps],
        }

    def __post_init__(self) -> None:
        for name, values, steps in (
            ("train", self.train_loss, self.train_steps),
            ("validation", self.validation_loss, self.validation_steps),
        ):
            if len(values) != len(steps):
                raise ValueError(
                    f"{len(values)} {name} losses against {len(steps)} step "
                    "indices: an unpairable series cannot be aligned to "
                    "anything later"
                )


def growth_moment_block(
    *,
    trigger: TriggerObservation | None,
    history: SegmentHistory | None,
    optimizer_moments: Sequence[Mapping[str, Any]] | None,
    store: Any = None,
    trigger_reason: str = "no admission rule reported an observation",
) -> dict[str, Any]:
    """The whole section 6.5 block for one EVENT.

    Built once per event and referenced from every row of it. The two large
    parts go to the store; the trigger observation is dozens of floats and
    stays in the row where a human can read the decision that opened the
    event.
    """
    block: dict[str, Any] = {
        "trigger": (
            trigger.as_row_value() if trigger is not None
            else unobserved_trigger(trigger_reason)
        ),
        "segment_history": _stored(
            store,
            None if history is None else history.as_payload(),
            TRAJECTORY_SCHEMA_ID,
            "no segment history was supplied",
        ),
        "optimizer_moments": _stored(
            store,
            None if optimizer_moments is None else [dict(m) for m in optimizer_moments],
            OPTIMIZER_SCHEMA_ID,
            "no optimizer moments were read",
        ),
    }
    return block


def _stored(store: Any, payload: Any, schema_id: str, absent_reason: str) -> dict[str, Any]:
    if payload is None:
        return {
            "status": MeasurementStatus.NOT_MEASURABLE.value,
            "reason": absent_reason,
        }
    if store is None:
        return {
            "status": MeasurementStatus.NOT_MEASURABLE.value,
            "reason": "no side store was injected; the trajectories cannot be kept",
        }
    try:
        ref = store.put(payload, schema_id=schema_id)
    except (OSError, ValueError, TypeError) as exc:
        return {
            "status": MeasurementStatus.NOT_MEASURABLE.value,
            "reason": f"the payload could not be stored: {type(exc).__name__}: {exc}",
        }
    value = ref.as_row_value()
    value["status"] = MeasurementStatus.MEASURED.value
    value["reason"] = ""
    return value


def _optional_float(value: float | None) -> float | None:
    return None if value is None else float(value)


def unobserved_growth_moment(reason: str) -> dict[str, Any]:
    """A whole block that was never read, all three sections saying why.

    Distinct from a block whose sections happen to be empty: this one names
    the wiring that did not happen, which is the difference between a fact
    about the run and a fact about the code.
    """
    return growth_moment_block(
        trigger=None,
        history=None,
        optimizer_moments=None,
        trigger_reason=reason,
    )


__all__ = [
    "TriggerObservation",
    "SegmentHistory",
    "TRIGGER_VERDICTS",
    "TRAJECTORY_SCHEMA_ID",
    "OPTIMIZER_SCHEMA_ID",
    "growth_moment_block",
    "unobserved_trigger",
    "unobserved_growth_moment",
]
