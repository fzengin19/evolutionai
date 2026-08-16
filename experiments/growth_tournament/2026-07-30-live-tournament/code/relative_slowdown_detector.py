"""The growth trigger: relative slowdown of the loss drop + gradient balance.

`[G4 2026-08-02]` The user's rule, verbatim: *"gradyan akisina ve loss
dususune bakacak ona gore buyumeyi tetikleyecek ... asla sabit token
limiti olmicak"* -- watch the gradient flow and the loss drop, and grow
on that; never a fixed token budget.

Why the obvious rule (absolute flatness) CANNOT work here
=========================================================
The production base rule asks "has the improvement over a trailing
token window fallen below 0.3%?". Measured on the real base run
(``code/calibrate_saturation.py`` over ``runs/base/scale_5``, 65 evals,
33M..2,130M tokens) it fired **0/65**, and the telemetry names the
single blocking clause: ``cond_val_flat`` was true 0/65 while
``cond_min_tokens`` 18/65, ``windows_covered`` 34/65 and
``cond_grad_balanced`` 56/65 all became true at times. The rule is not
broken -- the model genuinely never flattened. Even at 2,130M tokens
the trailing improvement was 0.0057, still above the 0.003 threshold.

Inside Kosu A's 150M-token base budget the curve is nowhere near flat:
the per-eval drops are +0.4056, +0.1770, +0.1075. **No absolute
flatness threshold can fire in this budget**, however it is tuned.

The rule that does work: the drop relative to THIS segment's own start
=====================================================================
The drop divided by the segment's FIRST drop is scale-free -- it starts
at 1.0 by construction and decays as the curve bends, at any budget.
Measured on the same base curve:

======  ======================
tokens  drop / first drop
======  ======================
  66M   1.0000
  98M   0.4364   <- inside Kosu A's base budget
 131M   0.2649   <- inside Kosu A's base budget
 164M   0.1640
 197M   0.1175
======  ======================

No token counter appears anywhere in the rule.

`[CORRECTION 2026-08-02, same day]` This paragraph originally ended
"so a ratio threshold around 0.25-0.30 fires INSIDE the budget." That
was wrong twice over and is corrected here rather than quietly deleted.

**(a) The table above is NOT the quantity this class computes.** Those
are PER-EVAL ratios. ``should_grow`` with ``smoothing=2`` computes
``mean(last 2 drops) / mean(first 2 drops)`` and refuses to answer
before ``2*smoothing = 4`` drops exist. Re-measured on the same curve:

=========  ========================  ==============  ==================
smoothing  first computable point    value there     crosses 0.30 at
=========  ========================  ==============  ==================
1          98M                       0.4364          131M
**2**      **164M**                  **0.2986**      **164M**
3          229M                      0.2199          229M
=========  ========================  ==============  ==================

At the production ``smoothing=2`` the fourth drop lands at 164M --
OUTSIDE the 150M base budget -- and the value clears 0.30 by 0.5%.

**(b) But the base curve is not this detector's input at all.**
``GrowthController.__init__`` starts ``_history`` EMPTY
(``growth_controller.py:285``), so the base phase's 65 evals never
reach the trigger. The only curve it sees is the growth phase's own,
where 4 drops = 5 rounds = 8.2M tokens and fit easily.

**What genuinely does not transfer: the look cadence is 20x finer.**
The threshold was read off a curve spaced 33M tokens apart. Production
spacing is ``50 steps * 128 micro_batch * 1 accum * 256 seq =
1,638,400`` tokens. The ratio itself IS spacing-invariant -- the window
width cancels between reference and current (drop ~ d(t)*delta, so
ratio = d(t)/d(t0)) -- so the threshold's MEANING ("the improvement
rate has fallen to 30% of this segment's opening rate") carries over.
What does not carry over is *when* it fires and whether round-to-round
wobble drowns it: near the firing point the expected per-round drop is
~0.0013 against G8's +-0.0005 fixed-stream resolution, only ~2.6x.
Measurement noise is zero (G8) but SGD wobble is UNMEASURED. Both are
recorded as **undecided** and handed to G5's third question; the
threshold and the smoothing are deliberately NOT tuned on a guess.

The reference MUST reset at every growth event
==============================================
The ratio decays monotonically within a segment, so a single global
reference would be crossed once and then satisfied forever -- the
trigger would fire every round from then on, which is exactly today's
"grow every step" defect wearing a measured-looking number. Resetting
the reference after each dock also matches what growth physically does:
fresh capacity produces a fresh fast drop, that drop decays, and the
decay is the signal to grow again.

Gradient side
=============
``cond_grad_balanced`` from the base rule (``train_base.py:198-206``):
the coefficient of variation of the per-block gradient RMS, normalised
per block by ``sqrt(param_count)`` because the hybrid blocks have very
different parameter counts. It was true 56/65 on the real run -- a
working, rarely-blocking signal. Kept as an AND clause so a model whose
gradients are lopsided does not get more capacity piled on top.

**Scope limit, stated rather than discovered later.** Under frozen-base
growth only the island window is trainable after the first dock, so
exactly one block carries gradients and a coefficient of variation over
a single value is 0.0 by construction. The clause is discriminating
before the first commit and inert after it. The live-block count is
recorded with every verdict so this is visible in the run's data
instead of looking like a measured "balanced".
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from evolutionai.core.interfaces.growth import SaturationDetector

# Measured on runs/base/scale_5 (see the module docstring): the ratio
# passes 0.30 between the second and third eval inside Kosu A's base
# budget. Chosen from that curve, not guessed.
DEFAULT_RATIO_THRESHOLD = 0.30
# The base rule's own gradient-balance constant (train_base.py:206).
DEFAULT_GRAD_CV_MAX = 0.5
# Drops are averaged over this many consecutive evals at both ends so a
# single eval cannot trip the trigger. 2 is the smallest window that
# distinguishes a trend from a point; the val signal is deterministic
# (G8) so heavier smoothing is not needed.
DEFAULT_SMOOTHING = 2
# A newly docked Lego must remain at its terminal gate value for more than
# one validation decision.  A single exact 1.0 sample can be a transient
# optimizer projection, so admission waits for this many consecutive checks.
DEFAULT_GATE_CONFIRMATION_WINDOWS = 3


def grad_balance(net: Any) -> tuple[float | None, int]:
    """``(coefficient of variation of per-block grad RMS, live blocks)``.

    ``None`` when NO block carries a gradient, which the caller must
    treat as "cannot tell", never as "balanced". Gradients survive the
    measurement because ``TrainLoopImpl._effective_step`` zeroes at the
    START of a step (``loop.py:408``), so after ``run_segment`` returns
    the last step's gradients are still on the parameters.

    **The live-block count matters and is returned for that reason.**
    Under frozen-base growth only the island window is trainable
    (``trainable_window_blocks=1``), so after the first dock exactly
    ONE block carries gradients and the coefficient of variation is
    0.0 by construction -- a single value has no spread. The balance
    criterion is therefore only DISCRIMINATING while at least two
    blocks are trainable, which in this run means before the first
    commit. It is kept because it costs nothing and does real work in
    that window, but the count is recorded so a reader can never
    mistake "cv 0.0 with one live block" for a measured verdict.
    """
    from evolutionai.training.loop import per_block_grad_rms

    blocks = getattr(net, "blocks", None)
    if blocks is None:
        return None, 0
    rms, _counts = per_block_grad_rms(blocks)
    values = [v for v in rms if v is not None]
    if not values:
        return None, 0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(var) / max(mean, 1e-12), len(values)


def grad_balance_cv(net: Any) -> float | None:
    """``grad_balance`` without the count, for callers that only gate."""
    cv, _live = grad_balance(net)
    return cv


def _island_mean_grad_rms(net: Any) -> float | None:
    """Mean grad-RMS across the CURRENTLY TRAINABLE blocks only.

    The :func:`per_block_grad_rms` series has ``None`` for every frozen
    block (see this session's own shadow-telemetry data, e.g.
    ``[None, None, None, 3.2e-05]`` for a 1-block window, or
    ``[None, None, val, val]`` for the 2-block window the user's
    composite-trigger campaign adopts). MEAN, not sum (sum would scale
    with window size, confounding a size-2 window against a size-1 one)
    or max (max discards the weaker of the two trainable blocks'
    signal, which the 2-block window's whole point -- training two
    blocks together -- makes relevant).

    Returns ``None`` when ``net`` is missing or every block has a
    ``None`` grad-RMS (e.g. pre-session, or all-frozen under
    ``trainable_window_blocks=0``). Mirrors :func:`grad_balance`'s
    "cannot tell, never balanced" discipline.
    """
    from evolutionai.training.loop import per_block_grad_rms

    if net is None:
        return None
    rms, _counts = per_block_grad_rms(net.blocks)
    values = [v for v in rms if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


class RelativeSlowdownDetector(SaturationDetector):
    """Grow when this segment's loss drop has decayed to a fraction of
    its own opening drop, and the gradients are balanced.

    The ``SaturationDetector`` contract passes only the val-loss
    ``history``, so the gradient clause arrives through an injected
    callable rather than through the engine -- the engine stays
    unaware that this experiment looks at gradients at all.
    """

    def __init__(
        self,
        *,
        ratio_threshold: float = DEFAULT_RATIO_THRESHOLD,
        grad_cv_max: float = DEFAULT_GRAD_CV_MAX,
        smoothing: int = DEFAULT_SMOOTHING,
        grad_cv_fn: Callable[[], float | None] | None = None,
        grad_live_fn: Callable[[], int] | None = None,
    ) -> None:
        self._ratio_threshold = float(ratio_threshold)
        self._grad_cv_max = float(grad_cv_max)
        self._smoothing = max(1, int(smoothing))
        self._grad_cv_fn = grad_cv_fn
        self._grad_live_fn = grad_live_fn
        # Index into ``history`` at which the current segment starts.
        # Everything before it belongs to a previous segment and must
        # not contribute to either the reference or the current drop.
        self._segment_start = 0
        self._reference_drop: float | None = None
        # `[BUGFIX 2026-08-12]` This segment's BEST smoothed drop rate seen
        # so far, not a frozen opening-window average. See `should_grow`'s
        # comment for why the old fixed-opening reference deadlocks.
        self._peak_drop: float | None = None
        self._nonpositive_streak = 0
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
            "gate_open_streak": DEFAULT_GATE_CONFIRMATION_WINDOWS,
            "gate_confirmation_windows": DEFAULT_GATE_CONFIRMATION_WINDOWS,
        }

    # -- state ------------------------------------------------------------

    @property
    def latest(self) -> dict[str, Any]:
        """The last verdict with the numbers behind it, for telemetry."""
        return dict(self._latest)

    def note_growth_event(self, history_length: int) -> None:
        """Start a new segment: the next drops define a new reference.

        Called by the driver after a COMMIT. ``history_length`` is the
        val-history length at that moment, so the new segment begins
        after the last measurement of the old one.
        """
        self._segment_start = int(history_length)
        self._reference_drop = None
        self._peak_drop = None
        self._nonpositive_streak = 0
        latest = dict(self._latest)
        latest.update(
            {
                "reference_drop": None,
                "current_drop": None,
                "ratio": None,
                "grad_cv": None,
                "nonpositive_streak": 0,
            }
        )
        self._latest = latest

    def record_gate_blocked(
        self,
        *,
        gate_open_streak: int | None = None,
        gate_confirmation_windows: int | None = None,
        reason: str = "newest Lego gate is not terminally open",
        gate_diagnostics: dict[str, Any] | None = None,
    ) -> None:
        """Publish a refusal without pretending loss saturation fired."""
        latest = dict(self._latest)
        # Gate admission is not a saturation verdict. Do not carry the
        # previous segment's reference/ratio/gradient evidence into a row
        # whose only meaning is that the newest gate is still closed.
        latest["reference_drop"] = None
        latest["ratio"] = None
        latest["grad_cv"] = None
        latest["fired"] = False
        latest["gate_ready"] = False
        latest["reason"] = str(reason)
        latest["gate_open_streak"] = gate_open_streak
        latest["gate_confirmation_windows"] = gate_confirmation_windows
        # ONE nested key, never a ``**gate_diagnostics`` merge: a payload
        # reusing "gate_ready"/"reason"/... must not clobber the verdict
        # keys computed above.
        latest["gate_diagnostics"] = gate_diagnostics
        self._latest = latest

    def record_gate_ready(
        self,
        *,
        gate_open_streak: int,
        gate_confirmation_windows: int,
        gate_diagnostics: dict[str, Any] | None = None,
    ) -> None:
        """Attach the confirmed terminal-gate evidence to the verdict."""
        latest = dict(self._latest)
        latest["gate_ready"] = True
        latest["gate_open_streak"] = int(gate_open_streak)
        latest["gate_confirmation_windows"] = int(gate_confirmation_windows)
        latest["gate_diagnostics"] = gate_diagnostics
        self._latest = latest

    def observe_health(self, *, history: Sequence[float]) -> None:
        """Observe loss health without advancing saturation-window state.

        Gate admission uses this method while the newest Lego is still
        closed. It updates only the non-positive streak and scalar telemetry;
        the saturation reference/ratio remain untouched until the gate is
        confirmed open.
        """
        drops = self._drops(history)
        need = 2 * self._smoothing
        if len(drops) < need:
            return
        current = sum(drops[-self._smoothing :]) / self._smoothing
        if not math.isfinite(current):
            self._nonpositive_streak += 1
        elif current <= 0.0:
            self._nonpositive_streak += 1
        else:
            self._nonpositive_streak = 0
        latest = dict(self._latest)
        latest["current_drop"] = current if math.isfinite(current) else None
        latest["nonpositive_streak"] = int(self._nonpositive_streak)
        self._latest = latest

    # -- the rule ---------------------------------------------------------

    def _drops(self, history: Sequence[float]) -> list[float]:
        """Per-eval loss drops within the CURRENT segment only."""
        window = list(history)[self._segment_start :]
        return [window[i - 1] - window[i] for i in range(1, len(window))]

    def should_grow(self, *, history: Sequence[float]) -> bool:
        drops = self._drops(history)
        need = 2 * self._smoothing
        if len(drops) < need:
            self._record(
                False,
                f"only {len(drops)} drop(s) in this segment; need {need}",
                None, None, None, None,
            )
            return False

        recent = drops[-self._smoothing :]
        current = sum(recent) / len(recent)
        # `[BUGFIX 2026-08-12]` Reference is this segment's BEST smoothed
        # drop rate observed SO FAR, not a frozen average of the segment's
        # first `smoothing` drops. The old fixed-opening reference silently
        # assumed every segment opens at its fastest rate and decays from
        # there -- true for a coupled/gated dock (the new block's output
        # blends in immediately), but FALSE for a zero-init gateless dock
        # (`GatelessResidualMaskedBlock`): the new capacity contributes
        # exactly zero at the moment of docking, so the opening drops are
        # near-zero or even negative (loss briefly worsens once the base
        # freezes, before `residual_proj` unlocks) -- and the OLD
        # `opening = drops[:smoothing]` reference, a fixed list slice, was
        # captured from exactly that dip and never recomputed. Measured
        # live on 2026-08-12's gateless arm C run: `reference_drop` was
        # stuck at -0.000377 from round 24 through round 489 (469 rounds),
        # so `should_grow` could never fire again -- the run hit its
        # round ceiling with only 1 Lego ever committed, not because
        # growth had stopped helping (val_loss kept falling the whole
        # time) but because the admission signal was deadlocked.
        # Peak-tracking recovers automatically once the segment's rate
        # actually rises, and is IDENTICAL to the old behavior whenever a
        # segment opens at its fastest rate immediately (every
        # previously-measured gated arm's curve), since there the opening
        # average and the running peak coincide.
        #
        # The peak is SEEDED (first evaluation in the segment only) from
        # ``max(opening window, current window)`` rather than from
        # ``current`` alone: at the very first evaluation the "opening"
        # window (the segment's first `smoothing` drops) and the "recent"
        # window can already be different slices of the same short drop
        # list, and a fast-decaying segment's opening rate is the true
        # peak even though it is never revisited as `current` again.
        # Seeding from `current` alone would silently drop that opening
        # peak and produce a systematically too-favorable (too close to
        # 1.0) ratio on the very first evaluation. Every later call only
        # ever compares against the running max, so this seed cannot
        # reintroduce the frozen-forever bug above -- it is one initial
        # candidate, not a permanent value.
        if self._peak_drop is None:
            opening = drops[: self._smoothing]
            opening_mean = sum(opening) / len(opening)
            candidates = [current] + ([opening_mean] if math.isfinite(opening_mean) else [])
            self._peak_drop = max(candidates) if math.isfinite(current) else (
                opening_mean if math.isfinite(opening_mean) else None
            )
        elif math.isfinite(current):
            self._peak_drop = max(self._peak_drop, current)
        reference = self._peak_drop
        self._reference_drop = reference

        # A non-finite/missing validation signal is missing/invalid
        # evidence. In particular, ``nan <= 0`` and ``nan > threshold`` are
        # both false in Python, so ordinary comparisons alone could let a
        # NaN (or a not-yet-seen ``None``) ratio reach the fire branch.
        if reference is None or not math.isfinite(reference) or not math.isfinite(current):
            self._nonpositive_streak += 1
            self._record(
                False,
                "non-finite loss signal; growth refused",
                reference,
                current,
                None,
                None,
            )
            return False

        if reference <= 0.0:
            # No positive smoothed drop has been seen in this segment YET
            # (peak-tracked, so this keeps updating every call -- unlike
            # the old frozen-opening reference, this is not a permanent
            # state). A ratio against a non-positive reference is
            # meaningless -- refuse rather than produce a number that
            # happens to pass.
            self._record(
                False,
                f"no positive drop seen yet this segment (best so far "
                f"{reference:+.6f}); ratio undefined",
                reference, current, None, None,
            )
            return False

        ratio = current / reference
        if not math.isfinite(ratio):
            self._nonpositive_streak += 1
            self._record(
                False,
                "non-finite loss ratio; growth refused",
                reference,
                current,
                ratio,
                None,
            )
            return False
        grad_cv = self._grad_cv_fn() if self._grad_cv_fn is not None else None
        if current <= 0.0:
            self._nonpositive_streak += 1
            self._record(
                False,
                f"current loss drop is non-positive ({current:+.6f}); growth refused",
                reference, current, ratio, grad_cv,
            )
            return False
        self._nonpositive_streak = 0
        grad_live = self._grad_live_fn() if self._grad_live_fn is not None else None
        # A zero-block or unknown gradient stream is not evidence of balance.
        grad_ok = (
            grad_cv is not None
            and math.isfinite(float(grad_cv))
            and grad_cv < self._grad_cv_max
            and grad_live is not None
            and math.isfinite(float(grad_live))
            and int(grad_live) > 0
        )

        if ratio > self._ratio_threshold:
            self._record(
                False,
                f"still improving: ratio {ratio:.4f} > {self._ratio_threshold}",
                reference, current, ratio, grad_cv,
            )
            return False
        if not grad_ok:
            unknown = "unmeasurable" if grad_cv is None else f"{grad_cv:.4f}"
            self._record(
                False,
                f"loss has flattened (ratio {ratio:.4f}) but gradient balance "
                f"is {unknown} (needs < {self._grad_cv_max})",
                reference, current, ratio, grad_cv,
            )
            return False

        self._record(
            True,
            f"ratio {ratio:.4f} <= {self._ratio_threshold} and gradient cv "
            f"{grad_cv:.4f} < {self._grad_cv_max}",
            reference, current, ratio, grad_cv,
        )
        return True

    def _record(
        self,
        fired: bool,
        reason: str,
        reference: float | None,
        current: float | None,
        ratio: float | None,
        grad_cv: float | None,
    ) -> None:
        prior = self._latest
        self._latest = {
            "fired": bool(fired),
            "reason": reason,
            "reference_drop": reference,
            "current_drop": current,
            "ratio": ratio,
            "grad_cv": grad_cv,
            # See ``grad_balance``: with one live block the cv is 0.0
            # by construction, so the count is what tells a reader
            # whether the gradient clause actually decided anything.
            "grad_live_blocks": (
                self._grad_live_fn() if self._grad_live_fn is not None else None
            ),
            "nonpositive_streak": int(self._nonpositive_streak),
            "gate_ready": prior.get("gate_ready"),
            "gate_open_streak": prior.get("gate_open_streak"),
            "gate_confirmation_windows": prior.get(
                "gate_confirmation_windows"
            ),
            # Same carry-forward as the three keys above: the gate keys are
            # published by record_gate_blocked/record_gate_ready, and a
            # saturation verdict in the SAME round must not erase them.
            "gate_diagnostics": prior.get("gate_diagnostics"),
        }


class NaturalOrBackstopTrigger(SaturationDetector):
    """``natural`` first, a time-based ``backstop`` second.

    `[G4 2026-08-02]` Two things were conflated before this class
    existed. ``growth_interval_seconds`` was wired as a **stop
    condition**: an event taking longer than 2.5 h ENDED the run
    (``run_kosu_a.py`` growth loop). Under a saturation-driven trigger
    that is backwards -- a segment legitimately takes as long as it
    takes, and the measured curve says later segments take longer, not
    shorter. Ending the run there would report "event_ceiling" for a
    perfectly healthy run that simply had not saturated yet.

    So the interval becomes what RUN_SPEC §4.2 always called it: a
    BACKSTOP. If the natural rule has not fired within it, grow anyway
    and record the event as ``backstop``. The run then cannot produce
    zero growth events -- the failure mode the production rule's 0/65
    would otherwise have guaranteed -- while every event still carries
    an honest label saying which mechanism produced it.

    The clock is injected so tests can drive it without sleeping.
    """

    def __init__(
        self,
        natural: RelativeSlowdownDetector,
        *,
        interval_seconds: float,
        clock: Callable[[], float],
    ) -> None:
        self._natural = natural
        self._interval_seconds = float(interval_seconds)
        self._clock = clock
        self._segment_started_at = float(clock())
        self._last_trigger: str | None = None

    @property
    def natural(self) -> RelativeSlowdownDetector:
        return self._natural

    @property
    def last_trigger(self) -> str | None:
        """``"natural"`` / ``"backstop"`` / ``None`` (has not fired)."""
        return self._last_trigger

    def elapsed(self) -> float:
        return float(self._clock()) - self._segment_started_at

    def note_growth_event(self, history_length: int) -> None:
        self._natural.note_growth_event(history_length)
        self._segment_started_at = float(self._clock())

    def should_grow(self, *, history: Sequence[float]) -> bool:
        if self._natural.should_grow(history=history):
            self._last_trigger = "natural"
            return True
        if self.elapsed() > self._interval_seconds:
            self._last_trigger = "backstop"
            return True
        self._last_trigger = None
        return False


class GateAwareNaturalTrigger(SaturationDetector):
    """Natural saturation with a hard newest-gate admission barrier.

    A time limit is deliberately absent.  After a Lego is committed, the
    next growth decision remains blocked until the newly-added learnable
    gates report their terminal open value.  A gate-blocked verdict is
    recorded while waiting. The natural signal is observed for health
    telemetry, but its result is discarded and cannot bypass the gate
    barrier.
    """

    def __init__(
        self,
        natural: RelativeSlowdownDetector,
        *,
        gate_open_fn: Callable[[], bool],
        clock: Callable[[], float],
        gate_confirmation_windows: int = DEFAULT_GATE_CONFIRMATION_WINDOWS,
        gate_diagnostics_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        if int(gate_confirmation_windows) < 1:
            raise ValueError(
                "gate_confirmation_windows must be >= 1; "
                f"got {gate_confirmation_windows}"
            )
        self._natural = natural
        self._gate_open_fn = gate_open_fn
        self._clock = clock
        self._gate_confirmation_windows = int(gate_confirmation_windows)
        self._segment_started_at = float(clock())
        self._gate_required = False
        self._last_trigger: str | None = None
        self._gate_ready = True
        self._gate_open_streak = self._gate_confirmation_windows
        # Observation-only telemetry source. ``None`` (the default) keeps
        # every existing caller byte-for-byte: no diagnostics are read and
        # ``gate_diagnostics`` is published as ``None``.
        self._gate_diagnostics_fn = gate_diagnostics_fn

    @property
    def natural(self) -> RelativeSlowdownDetector:
        return self._natural

    @property
    def last_trigger(self) -> str | None:
        return self._last_trigger

    @property
    def gate_ready(self) -> bool:
        return bool(self._gate_ready)

    @property
    def gate_open_streak(self) -> int:
        return int(self._gate_open_streak)

    def elapsed(self) -> float:
        return float(self._clock()) - self._segment_started_at

    def note_growth_event(self, history_length: int) -> None:
        self._natural.note_growth_event(history_length)
        self._segment_started_at = float(self._clock())
        self._gate_required = True
        self._gate_ready = False
        self._gate_open_streak = 0
        self._last_trigger = None
        self._gate_error: str | None = None

    def should_grow(self, *, history: Sequence[float]) -> bool:
        if self._gate_required:
            self._gate_error = None
            try:
                gate_open = bool(self._gate_open_fn())
            except Exception as exc:
                gate_open = False
                self._gate_error = repr(exc)
            # Observation only, exactly like ``observe_health()`` below:
            # the snapshot is published alongside the verdict and can
            # never influence ``gate_open``, the streak, or the decision.
            gate_diagnostics: dict[str, Any] | None = None
            if self._gate_diagnostics_fn is not None:
                try:
                    gate_diagnostics = dict(self._gate_diagnostics_fn())
                except Exception as exc:  # noqa: BLE001 -- diagnostics must never abort the decision path
                    gate_diagnostics = {"error": repr(exc)}
            if gate_open:
                self._gate_open_streak += 1
            else:
                self._gate_open_streak = 0
            was_gate_ready = self._gate_ready
            self._gate_ready = (
                self._gate_open_streak >= self._gate_confirmation_windows
            )
            if not self._gate_ready:
                # Keep the loss/health stream current while admission is
                # blocked. This is observation only: the natural result is
                # deliberately discarded below, and the gate remains the
                # hard admission barrier.
                self._natural.observe_health(history=history)
                reason = "newest Lego gate is not terminally open"
                if self._gate_error is not None:
                    reason = f"gate inspection failed: {self._gate_error}"
                self._natural.record_gate_blocked(
                    gate_open_streak=int(self._gate_open_streak),
                    gate_confirmation_windows=int(
                        self._gate_confirmation_windows
                    ),
                    reason=reason,
                    gate_diagnostics=gate_diagnostics,
                )
                self._last_trigger = None
                return False
            just_confirmed = not was_gate_ready
            if just_confirmed:
                # Saturation is eligible only AFTER admission. Discard all
                # pre-open loss windows and start the natural reference at
                # the first post-confirmation validation point.
                self._natural.note_growth_event(len(history))
            self._natural.record_gate_ready(
                gate_open_streak=int(self._gate_open_streak),
                gate_confirmation_windows=int(self._gate_confirmation_windows),
                gate_diagnostics=gate_diagnostics,
            )
        natural_decision = self._natural.should_grow(history=history)
        self._last_trigger = "natural" if natural_decision else None
        return bool(natural_decision)
