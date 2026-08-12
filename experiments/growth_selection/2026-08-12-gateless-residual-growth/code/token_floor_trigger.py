"""Token-floor admission gate (2026-08-12, arm C follow-up: "v2").

Wraps the real ``RelativeSlowdownDetector`` with an additional hard
floor: refuse to admit growth until at least ``min_tokens_floor``
tokens have been trained in the CURRENT segment (since the last
commit), regardless of what the inner detector's ratio says.

Why this exists (measured on the first gateless-arm-C run,
``runs/kosu_a_gateless_debug``, after the frozen-reference detector
bug was fixed): the relative-slowdown rule fires as soon as THIS
segment's own improvement rate decays to ``ratio_threshold`` of ITS
OWN peak rate -- a purely RELATIVE signal. Once the model is already
near-converged (val_loss oscillating ~4.026 by round ~500), a
segment's peak rate is itself tiny, so "decayed to threshold-of-a-
tiny-number" can be satisfied in a dozen rounds even though the
ABSOLUTE token investment is tiny too. Measured: the 2nd Lego fired
after only 12 rounds / ~113M tokens, for a val_loss drop of 0.00019
-- close to the model's own round-to-round measurement noise (~8e-5,
measured on a fixed-size window with zero growth). The 3rd Lego's
partial segment showed the same shape. Neither had a fair chance to
reach anything like the 1st Lego's own eventual ceiling (which took
469 rounds / 4.4B tokens to fully play out).

This gate enforces a MINIMUM absolute token budget, proportional to
a representative Lego's own parameter count, before the relative
signal is even consulted -- so an early relative dip cannot
short-circuit a Lego's training before it has had a fair, comparable
runway to the 1st Lego's.

``min_tokens_floor`` is precomputed OUTSIDE this class (see the
launcher script) as ``tokens_per_param_floor * representative_added_
params``. This class does not compute it itself and does not attempt
live parameter introspection -- the ``SaturationDetector`` contract
this wraps only ever sees the val-loss history
(``relative_slowdown_detector.py``'s own module docstring makes the
same point about the base class), so a per-Lego EXACT added-param
count is not observable from here. The floor is therefore a fixed
approximation, using the one Lego size this project has actually
measured (arm C's 1st commit: 6,197,383 added params) as the
representative size for this tournament pool -- documented as an
approximation, not pretended to be exact per-Lego tracking.
"""
from __future__ import annotations

from typing import Any, Sequence

from evolutionai.core.interfaces.growth import SaturationDetector

__all__ = ["TokenFloorGatedTrigger"]


class TokenFloorGatedTrigger(SaturationDetector):
    """Refuses growth until >= ``min_tokens_floor`` tokens trained this segment.

    Wraps ANY ``SaturationDetector`` (a bare ``RelativeSlowdownDetector``
    or an already-composed trigger). ``should_grow`` is assumed to be
    called exactly once per round by the driver's round loop (matching
    every existing trigger class in this file's sibling,
    ``relative_slowdown_detector.py``) -- the round counter here is
    this wrapper's OWN count of ``should_grow`` calls since the last
    segment reset, not read from any external round index.
    """

    def __init__(
        self,
        inner: SaturationDetector,
        *,
        tokens_per_round: int,
        min_tokens_floor: int,
    ) -> None:
        self._inner = inner
        self._tokens_per_round = int(tokens_per_round)
        self._min_tokens_floor = int(min_tokens_floor)
        self._rounds_in_segment = 0

    @property
    def inner(self) -> SaturationDetector:
        return self._inner

    @property
    def natural(self) -> Any:
        """Mirrors ``GateAwareNaturalTrigger``/``NaturalOrBackstopTrigger``'s
        surface so ``RoundLogger`` finds the real ``RelativeSlowdownDetector``
        (directly, or one level further down if ``inner`` is itself a
        wrapper) at ``wrapped.natural.latest`` -- see
        ``round_logger.py``'s own fallback-chain comment.
        """
        return getattr(self._inner, "natural", self._inner)

    @property
    def last_trigger(self) -> str | None:
        return getattr(self._inner, "last_trigger", None)

    def note_growth_event(self, history_length: int) -> None:
        inner_reset = getattr(self._inner, "note_growth_event", None)
        if inner_reset is not None:
            inner_reset(history_length)
        self._rounds_in_segment = 0

    def should_grow(self, *, history: Sequence[float]) -> bool:
        self._rounds_in_segment += 1
        tokens_so_far = self._rounds_in_segment * self._tokens_per_round
        if tokens_so_far < self._min_tokens_floor:
            return False
        return bool(self._inner.should_grow(history=history))
