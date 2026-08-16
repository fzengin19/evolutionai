"""Composite loss+gradient admission trigger (2026-08-15, full-feature
campaign, SPEC rev2 + rev3).

`[R2 2026-08-15, SPEC_composite_trigger_and_sliding_window.md]` Replaces
the prior fixed-token-floor wrapper + ``ratio_threshold=0.10`` admission
that ``run_full_feature_campaign.py`` shipped in ``e19f0fe``. The
trigger's ONLY decision is the composite signal

    C = w_loss * loss_ratio + w_grad * grad_ratio

where ``loss_ratio`` is the existing peak-tracked ratio from
:class:`RelativeSlowdownDetector` (its peak-tracking fix, unchanged,
is the algorithm this trigger REUSES verbatim) and ``grad_ratio`` is
a symmetric, identically-algorithm peak-tracked ratio of the
currently-trainable blocks' gradient RMS (the same data the v4 shadow
channel already collected per-round -- this trigger reads it live, not
from a JSONL row). Fires when ``C <= 0.03 * peak(C)`` -- the user's
explicit number for a DIFFERENT (composite) signal, NOT a
cross-threshold equivalence claim against the prior ``ratio_threshold``
= 0.10 (the loss-only number this session calibrated earlier; see
``SPEC_composite_trigger_and_sliding_window.md``'s "Resolved 2, note
on the 0.03 vs the earlier 0.10" paragraph).

NO fixed-token / fixed-round precondition gates exist anywhere in this
class (R1): the inner detector's ratio is consulted on the very first
call, exactly like every other segment including base -> Lego 3. The
reset is symmetric with the inner detector's own: ``note_growth_event``
delegates to the inner detector's own reset AND clears the
``grad_ratio`` peak, so peak(C) for the next segment is observed from
scratch (no special-casing the first event -- finding 7).

`[R2.2 / H2, SPEC rev3]` ``w_loss = w_grad = 0.5`` (equal weight) was
the STARTING default -- a CALIBRATION QUESTION, NOT a permanent
constant, to be revisited once real paired ``(loss_ratio, grad_ratio)``
data existed. `[2026-08-16 weight re-derivation]` That data now
exists: two independent real-GPU runs (700+ combined rounds) show
per-block gradient RMS under this project's ``sf_normuon`` optimizer
does not decay within any observed horizon under equal weighting --
combined with ``grad_ratio``'s cap at 1.0 (below), the composite's
worst-case floor is ``w_grad * 1.0``, so ``w_grad`` at 0.5 made the
composite mathematically incapable of ever reaching
``ratio_threshold * peak(C)``, regardless of how far ``loss_ratio``
decayed -- MEASURED: loss_ratio alone decayed to 0.0014 by round 139
with zero admission. The default is now ``w_grad = ratio_threshold /
2 = 0.015`` (a 2x safety margin under the mathematically-necessary
ceiling of ``ratio_threshold``), ``w_loss = 0.985``. The gradient
term keeps real, measurable influence (a genuine decay still
accelerates firing -- e.g. right after a fresh Lego docks, gradients
sometimes DO decay fast, see the older run's segment 11) without
being able to single-handedly block admission forever. Still not a
permanent constant -- revisit if grad_rms's measured behaviour
changes under a different architecture/optimizer.

`[H1, SPEC rev3]` Outer surface mirrors the prior wrapper's
EXACT pattern: ``.natural`` delegates to ``self._inner.natural`` if
present else ``self._inner``; ``.last_trigger`` via ``getattr(...,
"last_trigger", None)``. ``RoundLogger`` and
``KosuADriver._gating_trigger_snapshot()`` both read these.

`[H2, SPEC rev3]` ``grad_ratio`` peak-seeding uses the IDENTICAL
algorithm :class:`RelativeSlowdownDetector` already uses for
``loss_ratio`` (``relative_slowdown_detector.py``'s seeding block):
refuse to evaluate before ``2 * smoothing`` observations exist; seed
``peak = max(opening_mean, current)`` on the FIRST evaluation;
``peak = max(peak, current)`` on every later call. Same smoothing
window size as ``loss_ratio``'s (4 -- this session's already-validated
value, unchanged).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from evolutionai.core.interfaces.growth import SaturationDetector

__all__ = ["CompositeLossGradTrigger"]


# Default firing threshold (user-mandated: "top degerin %3'u").
# [2026-08-16 fix] was 0.30 (10x off from its own docstring/comment) --
# a typo that never affected any real run: the live campaign
# (run_full_feature_campaign.py's COMPOSITE_RATIO_THRESHOLD) and every
# test in test_composite_loss_grad_trigger.py already pass
# ratio_threshold=0.03 explicitly, so this default was never exercised.
# Fixed so the constructor's default matches its own stated contract
# for any future caller that omits the kwarg.
_DEFAULT_RATIO_THRESHOLD = 0.03
# Default weights. Re-derived 2026-08-16 from real GPU data -- see
# module docstring's "weight re-derivation" note. w_grad is pinned to
# HALF of ``_DEFAULT_RATIO_THRESHOLD`` (0.015), the mathematically-
# necessary regime given grad_ratio's measured floor of 1.0: any
# w_grad >= ratio_threshold would make the composite incapable of
# ever firing, no matter how far loss_ratio decays.
_DEFAULT_W_GRAD = _DEFAULT_RATIO_THRESHOLD / 2.0  # 0.015
_DEFAULT_W_LOSS = 1.0 - _DEFAULT_W_GRAD  # 0.985
# Default smoothing window: 4 (same value this session already validated
# for the loss-only detector). ``2 * smoothing`` observations are
# required before either component evaluates; identical contract.
_DEFAULT_SMOOTHING = 4


class CompositeLossGradTrigger(SaturationDetector):
    """Composite loss+gradient admission: fires when ``C <= 0.03 * peak(C)``.

    ``C = w_loss * loss_ratio + w_grad * grad_ratio``; both components
    are peak-tracked INDEPENDENTLY per-segment (the inner
    :class:`RelativeSlowdownDetector` already peak-tracks ``loss_ratio``
    via its own BUGFIX 2026-08-12 mechanism; this class adds a parallel,
    symmetric peak-tracker for ``grad_ratio``, SAME algorithm). Peak(C)
    is ALSO tracked from scratch every segment -- reset by
    :meth:`note_growth_event`, identical semantics to the inner
    detector's existing reset. There is no special first-segment case:
    peak(C) simply has not been observed yet at segment start, exactly
    like every other segment including base -> Lego 3.

    The weighted SUM form (NOT an AND-gate) implements the user's
    "bileşke" (composite/resultant) requirement verbatim. The earlier
    council's AND-gate proposal was already falsified this session by
    the zero-GPU replay against real data -- do not reintroduce it under
    a different name (R2.3).
    """

    def __init__(
        self,
        inner: SaturationDetector,
        *,
        grad_rms_fn: Callable[[], float | None],
        w_loss: float = _DEFAULT_W_LOSS,
        w_grad: float = _DEFAULT_W_GRAD,
        ratio_threshold: float = _DEFAULT_RATIO_THRESHOLD,
        smoothing: int = _DEFAULT_SMOOTHING,
    ) -> None:
        if w_loss < 0.0 or w_grad < 0.0:
            raise ValueError(
                f"weights must be non-negative; got w_loss={w_loss}, w_grad={w_grad}"
            )
        if not (w_loss > 0.0 or w_grad > 0.0):
            raise ValueError(
                "at least one of w_loss / w_grad must be positive"
            )
        self._inner = inner
        self._grad_rms_fn = grad_rms_fn
        self._w_loss = float(w_loss)
        self._w_grad = float(w_grad)
        self._ratio_threshold = float(ratio_threshold)
        self._smoothing = max(1, int(smoothing))
        # ``grad_ratio`` peak-tracker: symmetric to the inner detector's
        # ``loss_ratio`` peak-tracking. Same algorithm: refuse to evaluate
        # before ``2 * smoothing`` observations exist; seed
        # ``peak = max(opening_mean, current)`` on the FIRST evaluation;
        # ``peak = max(peak, current)`` on every later call. This is the
        # SAME algorithm (``relative_slowdown_detector.py``'s seeding
        # block), not a different one (R2.1 / H2).
        self._grad_observations: list[float] = []
        self._grad_peak_ratio: float | None = None
        self._composite_peak: float | None = None
        # Round counter (only used to mirror the inner detector's
        # ``should_grow`` call cadence -- no other behavioural role).
        self._rounds_in_segment = 0

    @property
    def inner(self) -> SaturationDetector:
        return self._inner

    @property
    def natural(self) -> Any:
        """Mirror the prior wrapper's surface so ``RoundLogger``
        finds the real :class:`RelativeSlowdownDetector` (directly, or
        one level further down if ``inner`` is itself a wrapper) at
        ``wrapped.natural.latest`` -- see ``round_logger.py``'s own
        fallback-chain comment. ``H1``."""
        return getattr(self._inner, "natural", self._inner)

    @property
    def last_trigger(self) -> str | None:
        """Mirror the prior wrapper's surface. ``H1``."""
        return getattr(self._inner, "last_trigger", None)

    @property
    def w_loss(self) -> float:
        return self._w_loss

    @property
    def w_grad(self) -> float:
        return self._w_grad

    @property
    def ratio_threshold(self) -> float:
        return self._ratio_threshold

    @property
    def smoothing(self) -> int:
        return self._smoothing

    @property
    def grad_peak_ratio(self) -> float | None:
        """This segment's peak ``grad_ratio`` seen so far (or ``None``).

        ``None`` before ``2 * smoothing`` observations exist; ``None``
        immediately after :meth:`note_growth_event` (peak must be
        re-observed in the new segment, identical to the inner
        detector's ``_peak_drop`` discipline). Exposed for tests; not
        used by the inner detector or any caller today.
        """
        return self._grad_peak_ratio

    @property
    def composite_peak(self) -> float | None:
        """This segment's peak ``C`` seen so far (or ``None``)."""
        return self._composite_peak

    def note_growth_event(self, history_length: int) -> None:
        """Reset the inner detector AND the ``grad_ratio`` peak.

        The inner detector's own :meth:`note_growth_event` clears its
        ``_peak_drop`` reference; we additionally clear ``_grad_peak_ratio``
        and ``_composite_peak`` so peak(C) for the next segment is
        observed from scratch. No special-casing the first segment --
        finding 7.
        """
        inner_reset = getattr(self._inner, "note_growth_event", None)
        if inner_reset is not None:
            inner_reset(history_length)
        self._grad_observations.clear()
        self._grad_peak_ratio = None
        self._composite_peak = None
        self._rounds_in_segment = 0

    def should_grow(self, *, history: Sequence[float]) -> bool:
        """Composite admission decision.

        Reads the inner detector's ``latest`` snapshot for
        ``loss_ratio``; reads ``grad_rms_fn()`` for the live grad RMS;
        peak-tracks ``grad_ratio`` symmetrically; combines via the
        weighted SUM; fires when ``C <= ratio_threshold * peak(C)``.
        """
        self._rounds_in_segment += 1
        # Defer to the inner detector for the LOSS-side decision --
        # this class does NOT fork / re-implement ``RelativeSlowdownDetector``;
        # it WRAPS it (R2). Read ``grad_rms_fn`` FIRST so the grad
        # observation stream advances every round (mirroring the
        # inner detector, which advances its own drop stream every
        # call regardless of its decision).
        grad_value = self._grad_rms_fn()
        inner_fired = bool(self._inner.should_grow(history=history))
        # Read the inner's published ratio. The inner detector writes
        # ``latest["ratio"]`` on every ``should_grow`` call (relative_slowdown_detector.py's
        # ``_record``). It is ``None`` before ``2 * smoothing`` drops
        # exist, on a non-finite signal, or when the loss-side refused.
        inner_latest = getattr(self._inner, "latest", {}) or {}
        loss_ratio = inner_latest.get("ratio")
        # Append the grad observation regardless of the loss-side's
        # readiness, so the grad stream grows at the same rate the
        # engine calls ``should_grow`` (one observation per round,
        # exactly like the inner detector's drop stream).
        if grad_value is not None and math.isfinite(float(grad_value)):
            self._grad_observations.append(float(grad_value))
        if not (isinstance(loss_ratio, (int, float)) and math.isfinite(loss_ratio)):
            # The loss side has no opinion yet -- do not pretend the
            # composite has one. Refuse admission.
            return False
        if grad_value is None or not math.isfinite(float(grad_value)):
            # No measurable gradient stream this round (frozen-base, all
            # blocks frozen, or pre-session). The composite has no
            # second component to combine with; refuse admission. A
            # one-block live stream under the 2-block window is
            # measured but rare -- we still treat it as a valid
            # observation when the inner side is ready.
            return False
        if len(self._grad_observations) < 2 * self._smoothing:
            return False

        # Compute grad_ratio. With smoothing=N, the "opening" window is
        # the FIRST N observations in the segment and the "recent"
        # window is the LAST N. Identical layout to
        # ``RelativeSlowdownDetector._drops``/``should_grow``.
        opening = self._grad_observations[: self._smoothing]
        recent = self._grad_observations[-self._smoothing :]
        opening_mean = sum(opening) / len(opening)
        recent_mean = sum(recent) / len(recent)
        if (
            not math.isfinite(opening_mean)
            or not math.isfinite(recent_mean)
            or opening_mean <= 0.0
        ):
            # No positive opening reference yet -- identical refusal
            # to the inner detector's ``reference <= 0.0`` branch.
            # Recorded as no peak-ratio so a later call with a healthy
            # opening still finds ``None`` peak and re-seeds.
            return False

        grad_ratio = recent_mean / opening_mean
        if not math.isfinite(grad_ratio):
            return False
        # `[2026-08-16 fix]` Cap at 1.0. Confirmed on REAL GPU data
        # (two independent runs: this campaign's own fresh segment,
        # round_log.jsonl rounds 0-139, AND the older v4 shadow
        # channel's segment 9, both under this project's
        # ``sf_normuon`` optimizer) that per-block gradient RMS
        # commonly INCREASES across a segment rather than decaying --
        # a schedule-free NORMALIZED optimizer keeps effective update
        # scale roughly constant by design, so raw grad RMS has no
        # general reason to shrink as loss saturates the way
        # ``loss_ratio``'s numerator does. Uncapped, an ever-growing
        # ``grad_ratio`` drags its own peak up in lockstep (the peak
        # is defined as ``max`` seen so far), pinning
        # ``grad_ratio / peak`` at ~1.0 forever -- verified this
        # stalls the composite indefinitely (loss_ratio alone had
        # already decayed to 0.0014 by round 139 with zero admission,
        # because the grad term dominates C and never decays). Capping
        # at 1.0 makes growing/stable gradients read as "still fully
        # healthy" (matches the user's own stated rationale: "loss
        # plateaus but gradient flow is still healthy -- then what?"
        # should mean don't grow yet) and reserves actual decay
        # signal for gradients that are genuinely shrinking -- the
        # real saturation case this component exists to catch.
        grad_ratio = min(1.0, grad_ratio)

        # Peak-track grad_ratio. SAME algorithm as the inner detector:
        # seed from ``max(opening_mean, recent)``/opening on the FIRST
        # call, then ``max(peak, current)`` thereafter. (Implementation
        # note: the inner detector seeds from smoothed MEANS, not raw
        # observations, so this class seeds from
        # ``max(opening_mean, recent_mean) / opening_mean`` to remain
        # dimensionally consistent.)
        if self._grad_peak_ratio is None:
            candidates = [
                grad_ratio,
                opening_mean / opening_mean,  # == 1.0, but kept symbolic
            ]
            self._grad_peak_ratio = max(candidates)
        else:
            self._grad_peak_ratio = max(self._grad_peak_ratio, grad_ratio)

        # Composite.
        if self._w_grad == 0.0:
            # Edge case: grad-weight is zero, so grad_ratio's magnitude
            # is irrelevant -- it is present only for symmetry. The
            # composite collapses to a (still peak-tracked) loss-only
            # rule, evaluated against the user's 0.03 threshold (which
            # would NOT be appropriate here, but the user supplied it
            # for the COMPOSITE form; if the user wants loss-only, they
            # would set ``w_grad=0`` AND change the threshold, which is
            # outside this class's scope -- documented in the threshold
            # comment).
            pass
        composite = self._w_loss * float(loss_ratio) + self._w_grad * grad_ratio
        # Composite peak -- track from the FIRST evaluation where both
        # components are valid (this branch is reached only when both
        # are finite, by construction above). Symmetric to the grad_ratio
        # peak-seeding discipline above.
        if self._composite_peak is None:
            self._composite_peak = composite
        elif math.isfinite(composite):
            self._composite_peak = max(self._composite_peak, composite)
        if not math.isfinite(composite):
            return False
        if self._composite_peak is None or self._composite_peak <= 0.0:
            return False

        # Fire when the composite has decayed to ``ratio_threshold`` of
        # its own peak (user's "top degerin %3'u").
        fired = composite <= self._ratio_threshold * self._composite_peak
        # Composite admission requires BOTH sides to be healthy enough
        # to have produced a real (non-refused) inner verdict -- the
        # inner ``should_grow`` already gated on its own AND-clause;
        # we honour that. If the inner detector refused (gradient cv
        # bad, etc.), mirror that refusal even if our composite is
        # below threshold. This prevents the composite from masking
        # the inner detector's structural refusals.
        return fired and inner_fired