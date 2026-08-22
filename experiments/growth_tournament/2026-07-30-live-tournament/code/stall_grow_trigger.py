"""Stall&Grow admission trigger (2026-08-22, plan
``PLAN_STALL_GROW_TRIGGER.md`` rev2).

The user's law, verbatim: watch the loss-improvement rate AND the
gradient health; when learning has stalled relative to its own best
rate AND the gradient is still alive, the model has exhausted its
capacity -- dock the next Lego. When learning stalls AND the gradient
is dead too, the run is broken -- HOLD. Never decide on a single
measurement: the last ``STALL_K`` observations carry the verdict.

Why this class exists (the lock the composite could never open)
==============================================================
``relative_slowdown_detector.py``'s ``should_grow`` hard-refuses when
the smoothed current drop is non-positive, and
``composite_loss_grad_trigger.py`` ends with ``return fired and
inner_fired``. A TRUE plateau (drop <= 0) can therefore never fire
growth -- the v9 campaign spun on exactly such a plateau (rounds
601-633, val_loss flat at 4.588x, grad_cv ~0.44) neither growing nor
holding. Here, ``current_drop <= 0`` is not a refusal: it is the
strongest stall evidence there is.

Decision rule (plan section 2, rev2)
====================================
Per evaluation round two flags are derived:

``stall``
    ``confirmed_reference > 0 and current/confirmed_reference <
    STALL_RATIO``. The reference is a CONFIRMED peak (see below), so a
    single lucky window cannot inflate it and trivialise the ratio.

``grad_ok``
    Measurable gradient AND ``grad_rms >= max(1e-12, 1% of this
    segment's grad-RMS peak)`` AND ``grad_cv < grad_cv_max`` AND at
    least one live block. The relative floor replaces the retired
    absolute ``1e-8`` constant, which sat 3-4 orders of magnitude
    below the measured 5e-4..1.3e-3 band and could never fire. The
    floor and the CV measure DIFFERENT things (aliveness vs
    across-block balance) and are kept as separate conjuncts.

The last ``STALL_K`` ``(stall, grad_ok)`` observations decide:

* K x (stall, healthy)  -> GROW (with guards below)
* K x (stall, unhealthy)-> HOLD evidence (``hold_streak >= STALL_K``;
  the driver's health check reads exactly this counter)
* mixed evidence        -> wait (``gradient_evidence_mixed``); a
  destructive action on oscillating evidence is the one failure mode
  worse than waiting.

Symmetry note (plan section 4, rev2): HOLD requires the SAME K
consecutive observations as GROW. The old asymmetry (HOLD at streak 2
vs GROW at 3) was a real race: with grad_cv oscillating around its
0.5 threshold -- v9 measured 0.44, only 0.06 of margin -- HOLD could
kill the run before GROW ever reached 3.

Confirmed reference (plan section 2.3, rev2)
============================================
The segment OPENS with the mean of the first ``smoothing`` drops (an
average, inherently spike-resistant; trusted, ``confirmed``). A
mid-segment RAISE of the reference is only accepted after it is seen
in ``REFERENCE_CONFIRM_WINDOWS`` consecutive windows; a one-off spike
stays pending and never inflates the denominator. Firing additionally
requires a positive confirmed reference -- except through the
dead-reference grace path below.

Dead-reference grace (plan section 2.4, rev2)
=============================================
If no positive confirmed reference appears within
``NO_REF_GRACE_WINDOWS`` evaluated windows, stall is forced True: the
freshly docked capacity contributed nothing, so the next Lego comes.
Every fire through this path is LOUDLY marked (``[grace-dead-reference]``
in the reason text, ``grace_fired=True`` in ``latest``) so the first
occurrence gets human eyes; the regression gate + rollback remain the
last line of defence, not the only one. The grace counter resets on
``note_growth_event`` like every other piece of segment state.

Surface
=======
Mirrors ``CompositeLossGradTrigger``'s wrapper surface (H1):
``.natural`` delegates inward so ``RoundLogger`` finds the real
detector, ``.last_trigger`` via ``getattr``, ``latest`` publishes the
full legacy schema (``fired``/``reason``/``ratio``/``current_drop``/
``reference_drop``/``grad_cv``/``grad_live_blocks``/
``nonpositive_streak``/gate keys) PLUS the new audit fields
(``grow_streak``, ``hold_streak``, ``grad_rms``,
``grad_rms_floor_effective``, ``reference_set_at_round``,
``windows_since_reference``, ``reference_confirmed``,
``grace_evaluations``, ``grace_fired``). The inner
``RelativeSlowdownDetector`` is still advanced every call so its
telemetry stream (and ``RoundLogger``'s per-round cadence) stays
intact; its VERDICT is deliberately ignored -- the decision sentence
is this class's alone.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from evolutionai.core.interfaces.growth import SaturationDetector
from relative_slowdown_detector import DEFAULT_GRAD_CV_MAX

__all__ = [
    "DEFAULT_STALL_K",
    "DEFAULT_STALL_RATIO",
    "DEFAULT_GRAD_RMS_REL_FLOOR_RATIO",
    "DEFAULT_MIN_WINDOWS_IN_SEGMENT",
    "DEFAULT_NO_REF_GRACE_WINDOWS",
    "DEFAULT_REFERENCE_CONFIRM_WINDOWS",
    "StallGrowTrigger",
]

# The user's "son 3 olcum": both GROW and HOLD need this many
# consecutive stall observations (plan section 2.5).
DEFAULT_STALL_K = 3
# "Learning fell below this ratio of its own best rate" -- replayed
# offline against v9's real round_log: fires the second Lego at round
# 305 instead of the composite's 571 (plan section 1).
DEFAULT_STALL_RATIO = 0.10
# Relative gradient-aliveness floor: 1% of this segment's peak grad
# RMS. The retired absolute 1e-8 floor was a no-op against the
# measured band (plan section 2.1, rev2).
DEFAULT_GRAD_RMS_REL_FLOOR_RATIO = 0.01
# No admission before this many evaluated windows exist in the
# segment (raised to ``2 * smoothing`` internally so the opening and
# recent windows never overlap).
DEFAULT_MIN_WINDOWS_IN_SEGMENT = 4
# Dead-reference grace: this many evaluated windows without any
# positive confirmed reference count as stall (plan section 2.4).
DEFAULT_NO_REF_GRACE_WINDOWS = 20
# A mid-segment reference RAISE must be seen this many consecutive
# windows before it replaces the confirmed reference (plan 2.3).
DEFAULT_REFERENCE_CONFIRM_WINDOWS = 2
# Numeric guard under the relative floor so a segment whose grad-RMS
# peak is ~0 cannot make the floor exactly 0 and read "alive".
_GRAD_RMS_ABS_GUARD = 1e-12


class StallGrowTrigger(SaturationDetector):
    """K-of-K stall + healthy-gradient admission (see module docstring)."""

    # RoundLogger honours this flag: the wrapper publishes its OWN
    # verdict in ``latest`` and the logger must read it instead of
    # falling through to ``natural.latest`` (whose ``fired``/``reason``
    # belong to the inner detector's retired decision sentence).
    publishes_own_verdict = True

    # Run-identity label surfaced by the driver's status record: a run
    # that switches admission policy mid-campaign is no longer a
    # single-policy arm, and that fact must be IN the run's own data
    # (PLAN_STALL_GROW_TRIGGER.md rev2, wiring section).
    ADMISSION_POLICY = "stall_grow_k3_r10_v1"

    def __init__(
        self,
        inner: SaturationDetector,
        *,
        grad_rms_fn: Callable[[], float | None],
        grad_cv_fn: Callable[[], float | None] | None = None,
        grad_live_fn: Callable[[], int] | None = None,
        stall_k: int = DEFAULT_STALL_K,
        stall_ratio: float = DEFAULT_STALL_RATIO,
        grad_cv_max: float = DEFAULT_GRAD_CV_MAX,
        grad_rms_rel_floor_ratio: float = DEFAULT_GRAD_RMS_REL_FLOOR_RATIO,
        min_windows_in_segment: int = DEFAULT_MIN_WINDOWS_IN_SEGMENT,
        no_ref_grace_windows: int = DEFAULT_NO_REF_GRACE_WINDOWS,
        reference_confirm_windows: int = DEFAULT_REFERENCE_CONFIRM_WINDOWS,
        smoothing: int = 4,
    ) -> None:
        if int(stall_k) < 1:
            raise ValueError(f"stall_k must be >= 1; got {stall_k}")
        if not (0.0 < float(stall_ratio) <= 1.0):
            raise ValueError(
                f"stall_ratio must be in (0, 1]; got {stall_ratio}"
            )
        if not (0.0 < float(grad_rms_rel_floor_ratio) <= 1.0):
            raise ValueError(
                "grad_rms_rel_floor_ratio must be in (0, 1]; got "
                f"{grad_rms_rel_floor_ratio}"
            )
        if int(min_windows_in_segment) < 1:
            raise ValueError(
                f"min_windows_in_segment must be >= 1; got "
                f"{min_windows_in_segment}"
            )
        if int(no_ref_grace_windows) < 1:
            raise ValueError(
                f"no_ref_grace_windows must be >= 1; got "
                f"{no_ref_grace_windows}"
            )
        if int(reference_confirm_windows) < 1:
            raise ValueError(
                f"reference_confirm_windows must be >= 1; got "
                f"{reference_confirm_windows}"
            )
        self._inner = inner
        self._grad_rms_fn = grad_rms_fn
        # Gradient evidence is read DIRECTLY from the closures, never
        # from the inner detector's ``latest`` snapshot: the inner
        # publishes ``grad_cv=None`` on its refusal paths (short
        # history, non-positive reference) -- which are exactly the
        # regimes this trigger exists for -- so a snapshot read would
        # misread every plateau as "unmeasurable gradient" and turn
        # every grace/stall verdict into HOLD. ``None`` here falls back
        # to the inner detector's own injected closures (production
        # wiring attaches them there; private access is the established
        # pattern in this experiment lane -- the campaign already pokes
        # ``detector._ratio_threshold`` the same way).
        self._grad_cv_fn = grad_cv_fn if grad_cv_fn is not None else getattr(
            inner, "_grad_cv_fn", None
        )
        self._grad_live_fn = (
            grad_live_fn
            if grad_live_fn is not None
            else getattr(inner, "_grad_live_fn", None)
        )
        self._stall_k = int(stall_k)
        self._stall_ratio = float(stall_ratio)
        self._grad_cv_max = float(grad_cv_max)
        self._grad_rms_rel_floor_ratio = float(grad_rms_rel_floor_ratio)
        self._min_windows_in_segment = int(min_windows_in_segment)
        self._no_ref_grace_windows = int(no_ref_grace_windows)
        self._reference_confirm_windows = int(reference_confirm_windows)
        self._smoothing = max(1, int(smoothing))

        # Segment-scoped state -- ALL of it resets in note_growth_event.
        self._segment_start = 0
        self._confirmed_reference: float | None = None
        self._pending_reference: float | None = None
        self._pending_count = 0
        self._reference_set_at_round: int | None = None
        self._grace_evaluations = 0
        self._stall_via_grace = False
        self._grad_rms_peak: float | None = None
        self._grow_streak = 0
        self._hold_streak = 0
        self._rounds_seen = 0
        # Bounded trail of (stall, grad_ok) observations; the
        # mixed-evidence branch counts classes inside the last K.
        self._evidence: list[tuple[bool | None, bool]] = []
        self._latest: dict[str, Any] = {
            "fired": False,
            "reason": "no history yet",
            "reference_drop": None,
            "current_drop": None,
            "ratio": None,
            "grad_cv": None,
            "grad_live_blocks": None,
            "nonpositive_streak": 0,
            "gate_ready": True,
            "gate_open_streak": None,
            "gate_confirmation_windows": None,
            "gate_diagnostics": None,
            "grow_streak": 0,
            "hold_streak": 0,
            "grad_rms": None,
            "grad_rms_floor_effective": None,
            "grad_rms_segment_peak": None,
            "reference_set_at_round": None,
            "windows_since_reference": None,
            "reference_confirmed": False,
            "grace_evaluations": 0,
            "grace_fired": False,
        }

    # -- surface (H1) -----------------------------------------------------

    @property
    def inner(self) -> SaturationDetector:
        return self._inner

    @property
    def natural(self) -> Any:
        """``RoundLogger``/driver reach the real detector through this."""
        return getattr(self._inner, "natural", self._inner)

    @property
    def last_trigger(self) -> str | None:
        return getattr(self._inner, "last_trigger", None)

    @property
    def latest(self) -> dict[str, Any]:
        return dict(self._latest)

    @property
    def stall_k(self) -> int:
        return self._stall_k

    # -- segment lifecycle --------------------------------------------------

    def note_growth_event(self, history_length: int) -> None:
        """Reset EVERY piece of segment state, ours and the inner's.

        Includes the grace counter (plan section 2.4, rev2: pinned by
        test) -- a new segment must earn its own dead-reference verdict
        from scratch.
        """
        forward = getattr(self._inner, "note_growth_event", None)
        if forward is not None:
            forward(history_length)
        self._segment_start = int(history_length)
        self._confirmed_reference = None
        self._pending_reference = None
        self._pending_count = 0
        self._reference_set_at_round = None
        self._grace_evaluations = 0
        self._stall_via_grace = False
        self._grad_rms_peak = None
        self._grow_streak = 0
        self._hold_streak = 0
        self._evidence = []
        latest = dict(self._latest)
        latest.update(
            {
                "reference_drop": None,
                "current_drop": None,
                "ratio": None,
                "grad_cv": None,
                "grow_streak": 0,
                "hold_streak": 0,
                "grad_rms": None,
                "grad_rms_floor_effective": None,
                "grad_rms_segment_peak": None,
                "reference_set_at_round": None,
                "windows_since_reference": None,
                "reference_confirmed": False,
                "grace_evaluations": 0,
                "grace_fired": False,
            }
        )
        self._latest = latest

    # -- the rule ---------------------------------------------------------

    def _segment_drops(self, history: Sequence[float]) -> list[float]:
        """Per-eval drops within the CURRENT segment only.

        Identical windowing to ``RelativeSlowdownDetector._drops``
        (segment start index into the full history).
        """
        window = list(history)[self._segment_start :]
        return [window[i - 1] - window[i] for i in range(1, len(window))]

    def should_grow(self, *, history: Sequence[float]) -> bool:
        self._rounds_seen += 1
        # Advance the inner detector every call so its telemetry stream
        # (drop bookkeeping, grad closures, gate keys) stays in lockstep
        # with the engine's cadence. Its VERDICT is ignored -- see the
        # module docstring for why (the composite's structural lock).
        self._inner.should_grow(history=history)
        inner_latest = getattr(self._inner, "latest", {}) or {}
        if callable(inner_latest):
            inner_latest = inner_latest()

        drops = self._segment_drops(history)
        need = max(self._min_windows_in_segment, 2 * self._smoothing)

        # -- gradient side (always observed, every round) --------------
        grad_value = self._grad_rms_fn()
        grad_rms: float | None = None
        if grad_value is not None and math.isfinite(float(grad_value)):
            grad_rms = float(grad_value)
            if grad_rms > 0.0:
                self._grad_rms_peak = (
                    grad_rms
                    if self._grad_rms_peak is None
                    else max(self._grad_rms_peak, grad_rms)
                )
        floor_effective = max(
            _GRAD_RMS_ABS_GUARD,
            self._grad_rms_rel_floor_ratio * (self._grad_rms_peak or 0.0),
        )
        grad_cv = self._grad_cv_fn() if self._grad_cv_fn is not None else None
        grad_live = (
            self._grad_live_fn() if self._grad_live_fn is not None else None
        )
        grad_ok = (
            grad_rms is not None
            and grad_rms >= floor_effective
            and isinstance(grad_cv, (int, float))
            and math.isfinite(float(grad_cv))
            and float(grad_cv) < self._grad_cv_max
            and grad_live is not None
            and math.isfinite(float(grad_live))
            and int(grad_live) > 0
        )

        # -- loss side: confirmed reference + stall flag ----------------
        current: float | None = None
        ratio: float | None = None
        stall: bool | None = None
        reference = self._confirmed_reference
        if len(drops) >= self._smoothing:
            recent = drops[-self._smoothing :]
            current = sum(recent) / len(recent)
        if len(drops) >= need and current is not None and math.isfinite(current):
            if reference is None:
                # Seed from the OPENING mean (an average of the segment's
                # first ``smoothing`` drops -- spike-resistant by
                # construction) raised to the first current, mirroring
                # the inner detector's seeding shape.
                opening = drops[: self._smoothing]
                opening_mean = sum(opening) / len(opening)
                candidates = [current]
                if math.isfinite(opening_mean):
                    candidates.append(opening_mean)
                reference = max(candidates)
                self._confirmed_reference = reference
                self._reference_set_at_round = self._rounds_seen
                self._pending_reference = None
                self._pending_count = 0
            elif current > reference:
                # Mid-segment raise: pending until seen in
                # REFERENCE_CONFIRM_WINDOWS consecutive windows. A
                # one-off spike never becomes the denominator.
                if self._pending_reference == current:
                    self._pending_count += 1
                else:
                    self._pending_reference = current
                    self._pending_count = 1
                if self._pending_count >= self._reference_confirm_windows:
                    reference = current
                    self._confirmed_reference = reference
                    self._reference_set_at_round = self._rounds_seen
                    self._pending_reference = None
                    self._pending_count = 0
            else:
                self._pending_reference = None
                self._pending_count = 0
            self._stall_via_grace = False
            if math.isfinite(reference) and reference > 0.0:
                ratio = current / reference
                stall = ratio < self._stall_ratio
            elif current > 0.0:
                # No positive confirmed reference yet; the current window
                # is positive -- candidate for confirmation next round.
                stall = None
            else:
                # Neither a positive reference nor a positive current:
                # the dead-reference grace path.
                self._grace_evaluations += 1
                if self._grace_evaluations >= self._no_ref_grace_windows:
                    stall = True
                    self._stall_via_grace = True
                else:
                    stall = None
        elif len(drops) >= need:
            # Non-finite current: missing/invalid evidence.
            stall = None

        # -- streaks over the last K observations ----------------------
        self._evidence.append((stall, grad_ok))
        if len(self._evidence) > 64:
            del self._evidence[: -64]
        if stall is True and grad_ok:
            self._grow_streak += 1
        else:
            self._grow_streak = 0
        if stall is True and not grad_ok:
            self._hold_streak += 1
        else:
            self._hold_streak = 0

        # -- decision ----------------------------------------------------
        gate_ready = inner_latest.get("gate_ready")
        gate_ready = True if gate_ready is None else bool(gate_ready)
        fired = False
        if len(drops) < need:
            reason = f"only {len(drops)} evaluated window(s) in this segment; need {need}"
        elif gate_ready is False:
            reason = "newest Lego gate is not terminally open"
        elif self._grow_streak >= self._stall_k:
            fired = True
            grace_marker = (
                " [grace-dead-reference]" if self._stall_via_grace else ""
            )
            cv_text = "unmeasurable" if grad_cv is None else f"{float(grad_cv):.4f}"
            rms_text = "None" if grad_rms is None else f"{grad_rms:.3e}"
            floor_text = f"{floor_effective:.3e}"
            ratio_text = "n/a" if ratio is None else f"{ratio:.4f}"
            reason = (
                f"loss stalled {self._grow_streak}x (ratio "
                f"{ratio_text} < {self._stall_ratio}) with healthy gradient "
                f"(rms {rms_text} >= {floor_text}, cv {cv_text}) -- "
                f"grow{grace_marker}"
            )
        elif self._hold_streak >= self._stall_k:
            unknown = "unmeasurable" if grad_cv is None else f"{float(grad_cv):.4f}"
            reason = (
                f"broken run: loss stalled {self._hold_streak}x with "
                f"unhealthy gradient (cv {unknown}, needs < "
                f"{self._grad_cv_max})"
            )
        elif stall is True:
            window = self._recent_window()
            healthy = sum(1 for s, g in window if g)
            if len(window) >= self._stall_k and 0 < healthy < len(window):
                reason = (
                    f"gradient evidence mixed under loss stall "
                    f"(healthy {healthy}/{len(window)} in last "
                    f"{self._stall_k}) -- waiting for consistent evidence"
                )
            else:
                side = "healthy" if grad_ok else "unhealthy"
                reason = (
                    f"loss stall {max(self._grow_streak, self._hold_streak)} "
                    f"of {self._stall_k} with {side} gradient -- accumulating"
                )
        elif stall is False:
            ratio_text = "n/a" if ratio is None else f"{ratio:.4f}"
            reason = (
                f"still improving: ratio {ratio_text} >= {self._stall_ratio}"
            )
        elif reference is None or (
            math.isfinite(reference) and reference <= 0.0
        ):
            # Evaluable but no positive confirmed reference yet -- the
            # dead-reference grace is counting down (or a non-finite
            # current blocks judgement; that case keeps the legacy
            # non-finite refusal text below).
            reason = (
                f"no positive drop seen yet this segment "
                f"(grace {self._grace_evaluations}/"
                f"{self._no_ref_grace_windows})"
            )
        else:
            reason = "non-finite loss signal; growth refused"

        self._publish(
            fired=fired,
            reason=reason,
            reference=reference,
            current=current,
            ratio=ratio,
            grad_cv=grad_cv,
            grad_live=grad_live,
            grad_rms=grad_rms,
            floor_effective=floor_effective,
            inner_latest=inner_latest,
        )
        return fired

    def _recent_window(self) -> list[tuple[bool | None, bool]]:
        """The last ``stall_k`` (stall, grad_ok) observations."""
        return self._evidence[-self._stall_k :]

    def _publish(
        self,
        *,
        fired: bool,
        reason: str,
        reference: float | None,
        current: float | None,
        ratio: float | None,
        grad_cv: Any,
        grad_live: Any,
        grad_rms: float | None,
        floor_effective: float,
        inner_latest: dict[str, Any],
    ) -> None:
        prior = self._latest
        self._latest = {
            "fired": bool(fired),
            "reason": reason,
            "reference_drop": reference,
            "current_drop": current,
            "ratio": ratio,
            "grad_cv": grad_cv,
            "grad_live_blocks": grad_live,
            # Legacy schema continuity: the inner detector's loss-only
            # streak stays visible to existing readers.
            "nonpositive_streak": int(
                inner_latest.get("nonpositive_streak", 0) or 0
            ),
            "gate_ready": inner_latest.get("gate_ready", prior.get("gate_ready")),
            "gate_open_streak": inner_latest.get(
                "gate_open_streak", prior.get("gate_open_streak")
            ),
            "gate_confirmation_windows": inner_latest.get(
                "gate_confirmation_windows",
                prior.get("gate_confirmation_windows"),
            ),
            "gate_diagnostics": inner_latest.get(
                "gate_diagnostics", prior.get("gate_diagnostics")
            ),
            "grow_streak": int(self._grow_streak),
            "hold_streak": int(self._hold_streak),
            "grad_rms": grad_rms,
            "grad_rms_floor_effective": floor_effective,
            "grad_rms_segment_peak": self._grad_rms_peak,
            "reference_set_at_round": self._reference_set_at_round,
            "windows_since_reference": (
                None
                if self._reference_set_at_round is None
                else self._rounds_seen - self._reference_set_at_round
            ),
            "reference_confirmed": bool(
                reference is not None
                and math.isfinite(reference)
                and reference > 0.0
            ),
            "grace_evaluations": int(self._grace_evaluations),
            "grace_fired": bool(fired and self._stall_via_grace),
        }
