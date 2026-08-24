"""An instrument check: does the measuring apparatus read zero on a zero input?

Protocol section 4.9c. A candidate that cannot change anything is docked and
probed at N50 every event. Its measured drop must be EXACTLY zero, because
nothing trainable exists. If it is not zero, something is wrong with the
common-random-number alignment, the base-series computation, the sign
convention or the drop math -- and the run halts loudly rather than producing
a campaign's worth of quietly wrong labels.

**This is NOT the growth-versus-no-growth control arm that H7 rejects.** That
arm asks a scientific question the project treats as already answered. This
asks an engineering one, and it costs fifty forward passes per event.

**The construction is pinned, because the obvious version is impossible.** A
zero-layer block cannot be expressed -- the spec type rejects it -- so the
canary is a ONE-layer block, docked through the library's own mask wrapper
with:

* `learnable_gate=False`, so the gate is a BUFFER rather than a Parameter and
  contributes nothing to the island's parameter list;
* `gate_init=0.0`, at which the wrapper short-circuits its forward to the base
  branch, so the added branch is never evaluated at all;
* every parameter of the added branch carrying `requires_grad=False`.

The island-parameter filter therefore returns an empty list, the optimizer
receives no candidate parameters, and the grown loss series is identical to
the base loss series element by element.

The canary is built here, inside this line's own event, exactly as every other
candidate is docked. The production commit path is never involved, because the
canary is never committed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

#: The gate value at which the wrapper skips the added branch entirely.
INERT_GATE_VALUE = 0.0

#: The drop a correct instrument reports. Exactly zero -- not approximately.
EXPECTED_DROP = 0.0

CANARY_CANDIDATE_ID = "null_canary"


class CanaryFailure(RuntimeError):
    """The instrument did not read zero.

    Raised so the caller can write its halt marker and touch the stop sentinel
    BEFORE the exception propagates -- the growth controller catches exceptions
    raised inside the recipe and converts them into a rollback, so a bare raise
    would be silently downgraded to 'that event rolled back'.
    """


@dataclass(frozen=True)
class CanaryReading:
    """One event's instrument check."""

    event_index: int
    measured_drop: float | None
    series_identical: bool
    island_parameter_count: int
    gate_value: float
    passed: bool
    detail: str = ""

    def as_event_block(self) -> dict[str, object]:
        return {
            "candidate_id": CANARY_CANDIDATE_ID,
            "event_index": int(self.event_index),
            "measured_drop": self.measured_drop,
            "series_identical": bool(self.series_identical),
            "island_parameter_count": int(self.island_parameter_count),
            "gate_value": float(self.gate_value),
            "passed": bool(self.passed),
            "detail": self.detail,
            "expected_drop": EXPECTED_DROP,
        }


def build(base_block: Any, inert_block: Any, masked_block_factory: Any) -> Any:
    """Dock an inert one-layer block through the library's mask wrapper.

    `masked_block_factory` is the same seam the growth controller uses, so the
    canary travels the same code path as every other dock. Nothing is patched
    and nothing is subclassed.
    """
    for parameter in inert_block.parameters():
        parameter.requires_grad_(False)
    wrapper = masked_block_factory(
        base_block,
        inert_block,
        learnable_gate=False,
        gate_init=INERT_GATE_VALUE,
    )
    wrapper.set_mask(INERT_GATE_VALUE)
    return wrapper


def island_parameters(wrapper: Any) -> list[Any]:
    """The parameters an optimizer would receive for this dock.

    The ISLAND is the newly-added branch, not the whole wrapper: the base
    branch keeps its own trainability, and a dock does not change that. So the
    filter reads `wrapper.new`, which is exactly the set a growth optimizer is
    built over.

    For the canary this must be EMPTY. It is written as a filter over the LIVE
    wrapper rather than as an assertion about how it was built, because what
    matters is what the optimizer would actually be handed.
    """
    island = getattr(wrapper, "new", None)
    if island is None:
        raise AttributeError(
            "the canary needs a mask wrapper exposing its added branch as "
            f"`new`; got {type(wrapper).__name__}"
        )
    return [p for p in island.parameters() if p.requires_grad]


def check(
    *,
    event_index: int,
    base_loss_series: Sequence[float],
    grown_loss_series: Sequence[float],
    measured_drop: float | None,
    island_parameter_count: int,
    gate_value: float,
) -> CanaryReading:
    """Judge one instrument reading. Does not raise -- see `enforce`."""
    identical = len(base_loss_series) == len(grown_loss_series) and all(
        float(base) == float(grown)
        for base, grown in zip(base_loss_series, grown_loss_series)
    )
    problems: list[str] = []
    if not identical:
        problems.append(
            "the grown loss series is not identical to the base series "
            "element by element"
        )
    if measured_drop is None or not math.isfinite(float(measured_drop)):
        problems.append(f"the measured drop is {measured_drop!r}, not a finite number")
    elif float(measured_drop) != EXPECTED_DROP:
        problems.append(
            f"the measured drop is {measured_drop!r}, not exactly {EXPECTED_DROP}"
        )
    if int(island_parameter_count) != 0:
        problems.append(
            f"the optimizer would receive {island_parameter_count} candidate "
            "parameters; an inert block must contribute none"
        )
    if float(gate_value) != INERT_GATE_VALUE:
        problems.append(
            f"the gate reads {gate_value!r}, not the inert {INERT_GATE_VALUE}"
        )
    return CanaryReading(
        event_index=int(event_index),
        measured_drop=measured_drop,
        series_identical=identical,
        island_parameter_count=int(island_parameter_count),
        gate_value=float(gate_value),
        passed=not problems,
        detail="; ".join(problems),
    )


def enforce(reading: CanaryReading) -> CanaryReading:
    """Raise `CanaryFailure` unless the instrument read zero.

    Separated from `check` so the caller can record the reading in the event
    row FIRST and halt second: a failed canary is one of the most useful rows
    the factory can produce, and losing it to the exception that reports it
    would be a poor trade.
    """
    if not reading.passed:
        raise CanaryFailure(
            f"the null canary failed at event {reading.event_index}: "
            f"{reading.detail}. A campaign must not continue on an instrument "
            "that does not read zero on a zero input."
        )
    return reading
