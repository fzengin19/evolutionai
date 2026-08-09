"""M5 -- metrics + objective-broken rules (PURE lane: NO evolutionai import).

Consumes one ``probe_telemetry`` dict (M3's construct/identity/gate fields +
M4's CRN train-time series) and produces:
  * ``features``  -- SOFT signals for the future predictor (robust slope,
    extrapolated converged delta, island vs base grad summary, gate_delta);
  * ``objective_broken`` -- the DETERMINISTIC reject flag, separated by failure
    type; slope is deliberately NOT a flag (a correct grow can look flat early).

Thresholds are NOT hand-set here: ``RuleThresholds`` is a versioned value object
CALIBRATED on the Phase-1 known-bad controls (the smallest thresholds that flag
every control while sparing every reasonable candidate). The provisional values
below are placeholders for the dry-run harness only; Phase-1b overwrites them and
bumps ``version``.

This module is import-clean of ``evolutionai`` so it may live in the sealed lane
next to ``experiments/ab_harness/statistics.py``.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from statistics import median

# Failure types (mirror legos.CONTROL_PATHOLOGIES intent, but as REJECT reasons).
# ``diverge`` is the SUSTAINED/non-finite failure only; the TRANSIENT spike above
# base is the separate ``loss_spike`` flag (council 2026-07-12, judge finding #1:
# the two loss-excess definitions must be distinct labels, never one flag).
BROKEN_FLAGS = ("construct_fail", "identity_fail", "gate_delta_fail", "diverge",
                "dead_gradient", "loss_spike")

# Severity split (council 2026-07-12 synthesis). HARD flags are unconditional
# stops: the candidate cannot be trained further (construct/identity failure,
# non-finite or sustained divergence, no gradient at all). QUARANTINE flags mark
# attach-shock / transient-spike candidates: they are excluded from ranked
# selection but stay eligible for the seeded, capped rescue lane -- the
# shock-then-recover examples the predictor must learn from.
HARD_BROKEN_FLAGS = ("construct_fail", "identity_fail", "diverge", "dead_gradient")
QUARANTINE_FLAGS = ("gate_delta_fail", "loss_spike")


def classify_broken(flags: dict) -> tuple[bool, bool]:
    """(hard_broken, quarantined). Quarantined means SOFT-only breakage: at least
    one quarantine flag fired and no hard flag did. Mutually exclusive by
    construction."""
    hard = any(flags.get(k, False) for k in HARD_BROKEN_FLAGS)
    quarantined = (not hard) and any(flags.get(k, False) for k in QUARANTINE_FLAGS)
    return hard, quarantined


@dataclass(frozen=True)
class RuleThresholds:
    """Versioned, Phase-1-calibrated reject thresholds (placeholders until 1b).

    CALIBRATION (Phase-1b, on the REAL controls -- NOT hand-tuned here):
    ``dead_grad_floor`` in particular must sit ABOVE the largest island grad-rms
    a genuinely-dead control shows and BELOW the smallest a healthy candidate
    shows. A frozen-island control reports NO grad (None) so it is caught
    regardless of the floor; but a real MIS-INTEGRATED dead island can leak a
    tiny finite grad right at the floor (observed ~1.16e-9 vs a 1e-9 guess --
    that near-miss is exactly why the floor is a calibrated OUTPUT, not a
    constant). Phase-1b sweeps the controls and writes the separating value +
    bumps ``version``.
    """

    version: str = "provisional-0"
    gate_delta_eps: float = 1e-3      # commit-gate perturbation ceiling
    diverge_margin: float = 0.05      # grown CRN loss ENDS above base by this = diverge
    spike_bound: float = 1.0          # grown CRN loss SPIKES above base by this = diverge
    dead_grad_floor: float = 1e-9     # island grad-rms at/below this = silent
    slope_min_effect: float = 1e-3    # soft-only: below this, slope is "flat"

    def dump(self, path: Path | str) -> None:
        """Persist this calibration as a versioned JSON file (the audit record)."""
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "RuleThresholds":
        """Load a versioned calibration file. Unknown keys are ignored so a newer
        file stays loadable by older code; missing keys fall back to defaults."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})


# Which reject thresholds the KNOWN-BAD CONTROLS can separate, and which they
# cannot (so nothing is silently over-claimed as "calibrated"):
#   CALIBRATED  -- gate_delta_eps (non_fp_init control), spike_bound (divergent
#                  control's transient), dead_grad_floor (dead_island control).
#   NOT CALIBRATED (kept at documented defaults, stated reason):
#   * diverge_margin -- the SUSTAINED "worse-than-base" margin. The current
#     divergent control is TRANSIENT: its gate closes under training and it
#     returns to base by the end (caught by spike_bound), so it cannot separate a
#     sustained margin. Needs a sustained-divergence control that does not exist
#     yet; until then diverge_margin stays at its base default.
#   * slope_min_effect -- SOFT-only feature cutoff, never a reject rule (protocol:
#     "Slope is NOT a bare reject rule"), so there is no bad-control to separate
#     it against; it is not a separating calibration.
CALIBRATED_THRESHOLDS = ("gate_delta_eps", "spike_bound", "dead_grad_floor")
UNCALIBRATED_THRESHOLDS = ("diverge_margin", "slope_min_effect")


def _gate_delta_mag(tel) -> float:
    v = tel.get("gate_delta")
    return abs(float(v)) if v is not None else 0.0


def _spike_excess(tel) -> float:
    """Largest transient rise of grown CRN loss above the (constant) frozen base."""
    base = _finite(tel.get("crn_base_loss_series"))
    grown = _finite(tel.get("crn_grown_loss_series"))
    if not base or not grown:
        return 0.0
    return max(grown) - base[-1]


def _island_grad(tel) -> float:
    xs = _finite(tel.get("island_grad_rms_series"))
    return median(xs) if xs else 0.0  # all-None dead island -> 0.0


def _separate_high(reasonable, control, *, name: str) -> float:
    """Threshold where the BAD side is HIGH (gate_delta, spike): a value ABOVE
    every reasonable and BELOW the nearest control that actually exceeds them.
    Raises if NO control exercises this axis (the control set is incomplete --
    itself a finding, never a silent default)."""
    r_hi = max(reasonable) if reasonable else 0.0
    bad = [c for c in control if c > r_hi]
    if not bad:
        raise ValueError(f"{name}: no control exceeds reasonable max ({r_hi:.3e}) "
                         "-- axis not exercised by the control set")
    c_lo = min(bad)
    return math.sqrt(r_hi * c_lo) if r_hi > 0 else c_lo / 2.0


def _separate_low(reasonable, control, *, name: str) -> float:
    """Threshold where the BAD side is LOW (dead-gradient floor): a value BELOW
    every reasonable and ABOVE the nearest control that actually undercuts them."""
    r_lo = min(reasonable) if reasonable else float("inf")
    bad = [c for c in control if c < r_lo]
    if not bad:
        raise ValueError(f"{name}: no control sits below reasonable min ({r_lo:.3e}) "
                         "-- axis not exercised by the control set")
    c_hi = max(bad)
    return math.sqrt(c_hi * r_lo) if c_hi > 0 else r_lo / 10.0


def calibrate_thresholds(
    control_tels, reasonable_tels, *, version: str, base: RuleThresholds | None = None
) -> RuleThresholds:
    """PURE Phase-1b calibration: derive the SEPARABLE reject thresholds
    (``CALIBRATED_THRESHOLDS``) as the smallest values that flag every relevant
    control while sparing every reasonable candidate -- the geometric midpoint of
    the gap, else raise (overlap -> the probe under-discriminates on that axis,
    itself the finding). ``UNCALIBRATED_THRESHOLDS`` keep ``base`` defaults with a
    documented reason (see the module note). No GPU: consumes logged telemetry.

    ``control_tels`` must include the full control set (a non_fp_init, a divergent,
    and a dead_island telemetry) or the axis it exercises raises.
    """
    base = base or RuleThresholds()
    over = {
        "version": version,
        "gate_delta_eps": float(_separate_high(
            [_gate_delta_mag(t) for t in reasonable_tels],
            [_gate_delta_mag(t) for t in control_tels], name="gate_delta_eps")),
        "spike_bound": float(_separate_high(
            [_spike_excess(t) for t in reasonable_tels],
            [_spike_excess(t) for t in control_tels], name="spike_bound")),
        "dead_grad_floor": float(_separate_low(
            [_island_grad(t) for t in reasonable_tels],
            [_island_grad(t) for t in control_tels], name="dead_grad_floor")),
    }
    return replace(base, **over)


def _finite(xs) -> list[float]:
    """Only genuinely finite scalars survive: None AND NaN/Inf are dropped, so a
    poisoned series can never leak a non-finite value into a derived metric."""
    out: list[float] = []
    for x in (xs or []):
        if x is None:
            continue
        try:
            f = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def robust_slope(series, *, seed: int = 0, n_boot: int = 200) -> dict:
    """SOFT slope feature: first-window vs last-window median + a bootstrap band.

    Deterministic (seeded). Never a reject rule -- a correct grow starts near
    identity and can be flat/slightly-positive over a short probe.
    """
    xs = _finite(series)
    if len(xs) < 4:
        return {"first_window_median": None, "last_window_median": None,
                "slope": None, "ci_low": None, "ci_high": None, "n": len(xs)}
    w = max(1, len(xs) // 3)
    first, last = xs[:w], xs[-w:]
    fm, lm = median(first), median(last)
    span = max(1, len(xs) - 1)
    slope = (lm - fm) / span
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        f = median([rng.choice(first) for _ in first])
        g = median([rng.choice(last) for _ in last])
        boots.append((g - f) / span)
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1]
    return {"first_window_median": fm, "last_window_median": lm, "slope": slope,
            "ci_low": lo, "ci_high": hi, "n": len(xs)}


def extrapolated_converged_delta(delta_series) -> float | None:
    """SOFT: crude extrapolation of the base-vs-grown CRN delta toward its
    asymptote (last-window median). A real learning-curve fit replaces this in
    Phase 2; here it is only a feature, never a reject rule."""
    xs = _finite(delta_series)
    if len(xs) < 3:
        return None
    w = max(1, len(xs) // 3)
    return float(median(xs[-w:]))


def _has_nonfinite(xs) -> bool:
    """True if the RAW series holds any NaN OR Inf. Used for the diverge flag: an
    Inf-only divergence (bf16 CE = -log(0) with no NaN) must still flag `diverge`.
    (This must read the raw series, since ``_finite`` drops non-finite values.)"""
    return any(isinstance(x, float) and not math.isfinite(x) for x in (xs or []))


def objective_broken(tel: dict, thr: RuleThresholds) -> tuple[bool, dict, str]:
    """Deterministic reject flags by failure type. Returns (any, flags, reason)."""
    flags = dict.fromkeys(BROKEN_FLAGS, False)

    if tel.get("construct_error") is not None:
        flags["construct_fail"] = True
    if tel.get("identity_pass") is False:  # explicit False, not missing/None
        flags["identity_fail"] = True
    gd = tel.get("gate_delta")
    if gd is not None and gd > thr.gate_delta_eps:
        flags["gate_delta_fail"] = True

    base = _finite(tel.get("crn_base_loss_series"))
    grown = _finite(tel.get("crn_grown_loss_series"))
    if (_has_nonfinite(tel.get("crn_grown_loss_series"))
            or _has_nonfinite(tel.get("crn_base_loss_series"))):
        flags["diverge"] = True
    elif base and grown:
        # Two DISTINCT loss-excess failures against the frozen base on the same
        # CRN batch (judge finding #1 -- never conflated into one flag):
        #   diverge    = SUSTAINED: the grown loss ENDS above base by
        #                diverge_margin (hard -- training did not heal it);
        #   loss_spike = TRANSIENT: the grown loss exceeded base by spike_bound
        #                at ANY step (quarantine -- shock, possibly recovered).
        b = base[-1]
        if (grown[-1] - b) > thr.diverge_margin:
            flags["diverge"] = True
        if (max(grown) - b) > thr.spike_bound:
            flags["loss_spike"] = True

    # Frozen-base growth: ONLY the island trains, so there is no sibling
    # trainable block to compare against -- base_grad_rms is ~0 by construction.
    # A dead island (detached / gate stuck / zero-step OOM) shows island grad-rms
    # at the floor; over a SHORT probe a healthy island has grad well above it.
    # Two independent layers, both required:
    raw_isl = tel.get("island_grad_rms_series")
    isl = _finite(raw_isl)

    # (2a) Direct, most-reliable signal: SPEC §2a requires the comparison to
    # work for BOTH `steps_run` (live_probe.py:411 -- the live-tournament
    # convention) AND `steps_completed` (surrogate probe.py:267,331 -- the
    # per-call probe in growth_surrogate/, the path that originally triggered
    # G5). Both fields carry the same meaning here -- actually-completed
    # probe steps -- and a probe that did not run them is dead regardless
    # of which field the caller chose to record. live_probe.py:411 sets
    # `steps_run = steps_completed` directly, so on the live path the two
    # fields are not independent; the precedence rule below is purely a
    # convention (live_probe is the primary writer) and matters only when
    # the two diverge. We prefer `steps_run` when both are present and fall
    # back to `steps_completed` so the surrogate path is NOT a single-layer
    # defense -- only 2b would catch a zero-step probe there, defeating the
    # SPEC's defense-in-depth guarantee. Older / non-probe callers (~15 sites
    # -- accept_*.py, post_integration_runner.py, calibrate_scaled_thresholds.
    # py, ...) may populate neither; the existing row.get(field, default)
    # tolerance keeps them untouched, and (2b) catches the empty-series case.
    steps = tel.get("steps")
    steps_actual = tel.get("steps_run")
    if steps_actual is None:
        steps_actual = tel.get("steps_completed")
    if steps is not None and steps_actual is not None and steps_actual < steps:
        flags["dead_gradient"] = True
    # (2b) Series-only signal: a dead island is one where NO gradient reached
    # it. The previous outer `if raw_isl:` gate silently skipped the
    # empty-series case (e.g. a zero-step probe that records []) -- that gate
    # also let real partial probes leak through. `_has_nonfinite(raw_isl)` is
    # the EXPLODED-gradient exception: an Inf/NaN-only series is DIVERGENCE,
    # not death -- the meaning of dead_gradient is "no gradient reached the
    # island", the OPPOSITE of an explosion. On an empty series
    # `_has_nonfinite([])` is False (no exception to mask), so the empty case
    # correctly falls through to `not isl` below and the original intent
    # (`elif not isl`) finally runs.
    elif _has_nonfinite(raw_isl):
        pass
    elif not isl or median(isl) <= thr.dead_grad_floor:
        flags["dead_gradient"] = True

    fired = [k for k, v in flags.items() if v]
    return (len(fired) > 0), flags, ("+".join(fired) if fired else "clean")


# --------------------------------------------------------------------------
# Pre-registered joint recovery criterion (council 2026-07-12). Judged at the
# rescue horizon (N>=50) on quarantined candidates. Registered BEFORE any rescue
# data exists; the constants are part of the criterion id and must not be tuned
# on the data they label.
# --------------------------------------------------------------------------

RECOVERY_CRITERION_ID = "joint_recovery_1"
# The grown loss's last-window median may end at most this many spike_bounds
# above the frozen base -- the "loss excess closed" half of the joint criterion.
RECOVERY_EXCESS_MULT = 3.0
# The island must have received a finite gradient on at least this share of the
# probe steps -- a shock that "recovers" with a dead island is not a recovery.
RECOVERY_MIN_ALIVE_RATIO = 0.9


def recovery_criterion(tel: dict, thr: RuleThresholds, flags: dict) -> dict:
    """Deterministic shock-recovery verdict for one probe row (PURE).

    recovered == True requires ALL of (joint criterion, never loss-only):
      * no HARD flag fired (construct/identity/diverge/dead_gradient);
      * loss excess closed: last-window median of the grown CRN loss sits at
        most ``RECOVERY_EXCESS_MULT * spike_bound`` above the frozen base;
      * the attach shock actually healed: the grown loss returned to (or below)
        the exact attach-time loss at some step, or attach caused no rise;
      * the island stayed alive (finite grad on >= RECOVERY_MIN_ALIVE_RATIO of
        steps).
    Missing series -> recovered is None (unmeasurable, never a silent pass).
    """
    hard, _quarantined = classify_broken(flags)
    grown = _finite(tel.get("crn_grown_loss_series"))
    base = _finite(tel.get("crn_base_loss_series"))
    base_loss = tel.get("base_loss")
    if base_loss is None and base:
        base_loss = base[-1]
    attached = tel.get("attached_loss")
    if attached is None and grown:
        attached = grown[0]

    lw = _last_window_median(grown)
    excess = (lw - base_loss) if (lw is not None and base_loss is not None) else None
    excess_ok = (excess is not None
                 and excess <= RECOVERY_EXCESS_MULT * thr.spike_bound)

    shock_ok = None
    if grown and attached is not None and base_loss is not None:
        shock_ok = (attached <= base_loss
                    or any(v <= attached for v in grown))

    raw_isl = tel.get("island_grad_rms_series") or []
    alive_ratio = (len(_finite(raw_isl)) / len(raw_isl)) if raw_isl else None
    alive_ok = alive_ratio is not None and alive_ratio >= RECOVERY_MIN_ALIVE_RATIO

    measurable = (excess is not None and shock_ok is not None
                  and alive_ratio is not None)
    recovered = ((not hard) and excess_ok and bool(shock_ok) and alive_ok
                 if measurable else None)
    return {
        "criterion_id": RECOVERY_CRITERION_ID,
        "recovered": recovered,
        "hard_broken": hard,
        "last_window_excess": excess,
        "excess_bound": RECOVERY_EXCESS_MULT * thr.spike_bound,
        "excess_ok": excess_ok if measurable else None,
        "shock_recovered_ok": shock_ok,
        "island_alive_ratio": alive_ratio,
        "island_alive_ok": alive_ok if measurable else None,
    }


def features(tel: dict) -> dict:
    """SOFT feature vector for the future predictor (never a reject)."""
    isl = _finite(tel.get("island_grad_rms_series"))
    return {
        "gate_delta": tel.get("gate_delta"),
        "robust_slope": robust_slope(tel.get("crn_grown_loss_series")),
        "extrapolated_converged_delta": extrapolated_converged_delta(
            tel.get("crn_delta_series")
        ),
        "island_grad_rms_median": (median(isl) if isl else None),
        "island_grad_rms_last": (isl[-1] if isl else None),
        "base_grad_rms": tel.get("base_grad_rms"),
    }


# --------------------------------------------------------------------------
# Trajectory + cost-normalized features (campaign plan section 9.1/9.2). PURE:
# everything is derived from the RAW telemetry the probe already logs, so the
# formulas can change without a re-probe. Raw series stays the source of truth.
# --------------------------------------------------------------------------

def _ols_slope(ys) -> float | None:
    """Least-squares slope of ``ys`` vs index (None if <2 points / degenerate).
    Negative slope == loss dropping == improvement."""
    n = len(ys)
    if n < 2:
        return None
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0:
        return None
    num = sum((x - mx) * (y - my) for x, y in enumerate(ys))
    return num / den


def _last_window_median(xs) -> float | None:
    xs = _finite(xs)
    if len(xs) < 3:
        return None
    w = max(1, len(xs) // 3)
    return median(xs[-w:])


def _safe_div(a, b):
    """a/b, or None if either is missing or b == 0 (a null field, never a crash)."""
    if a is None or b is None or b == 0:
        return None
    return a / b


def trajectory_features(tel: dict, *, broken: dict | None = None) -> dict:
    """Shock / recovery / speed / safety summaries from the raw probe telemetry.

    attached_loss provenance: the EXACT pre-step value if the probe wrote it, else
    an APPROXIMATION from the post-step-1 grown loss (an OLD partial sample) --
    stamped ``approx_post_step_1`` so it is never mistaken for exact.
    """
    grown = _finite(tel.get("crn_grown_loss_series"))
    base_loss = tel.get("base_loss")
    if base_loss is None:
        b = _finite(tel.get("crn_base_loss_series"))
        base_loss = b[-1] if b else None

    if tel.get("attached_loss") is not None:
        attached = float(tel["attached_loss"])
        source = tel.get("attached_loss_source", "exact_pre_step")
    elif grown:
        attached = float(grown[0])
        source = "approx_post_step_1"   # back-compat: NOT exact
    else:
        attached, source = None, None

    def _pct(x):
        return (x / base_loss) if (x is not None and base_loss not in (None, 0)) else None

    initial_jump = (attached - base_loss) if (attached is not None and base_loss is not None) else None
    max_spike = (max(grown) - base_loss) if (grown and base_loss is not None) else None
    drop_from_attached = (attached - min(grown)) if (grown and attached is not None) else None
    drop_vs_base_last = (base_loss - grown[-1]) if (grown and base_loss is not None) else None
    lw = _last_window_median(grown)
    drop_vs_base_last_window = (base_loss - lw) if (lw is not None and base_loss is not None) else None

    ttr = None
    if grown and attached is not None:
        for i, v in enumerate(grown):
            if v <= attached:
                ttr = i
                break

    early = late = None
    if len(grown) >= 4:
        mid = len(grown) // 2
        early = _ols_slope(grown[:mid])
        late = _ols_slope(grown[mid:])
    slope_accel = (late - early) if (early is not None and late is not None) else None
    # human-readable POSITIVE signal: improvement accelerating = getting faster at
    # dropping loss = early_slope - late_slope > 0 (late is more negative).
    impr_accel = (early - late) if (early is not None and late is not None) else None

    raw_isl = tel.get("island_grad_rms_series") or []
    isl = _finite(raw_isl)
    alive = (len(isl) / len(raw_isl)) if raw_isl else None

    return {
        "base_loss": base_loss,
        "attached_loss": attached,
        "attached_loss_source": source,
        "initial_loss_jump": initial_jump,
        "initial_loss_jump_pct": _pct(initial_jump),
        "max_loss_spike": max_spike,
        "max_loss_spike_pct": _pct(max_spike),
        "loss_drop_from_attached": drop_from_attached,
        "loss_drop_vs_base_last": drop_vs_base_last,
        "loss_drop_vs_base_last_window": drop_vs_base_last_window,
        "time_to_recover_attached": ttr,
        "early_slope": early,
        "late_slope": late,
        "loss_slope_acceleration": slope_accel,
        "improvement_acceleration": impr_accel,
        "island_grad_alive_ratio": alive,
        "island_grad_median": (median(isl) if isl else None),
        "island_grad_last": (isl[-1] if isl else None),
        "gate_delta": tel.get("gate_delta"),
        "identity_pass": tel.get("identity_pass"),
        "dead_gradient": (broken.get("dead_gradient") if isinstance(broken, dict) else None),
    }


def _cost_normalized(tf: dict, cost: dict) -> dict:
    """Cost-normalize the trajectory improvement so raw loss is NEVER the lone
    signal. improvement = loss_drop_vs_base_last_window (base minus the converged
    grown loss). Any missing/zero denominator -> the field is null."""
    improvement = tf.get("loss_drop_vs_base_last_window")
    late = tf.get("late_slope")
    impr_accel = tf.get("improvement_acceleration")
    param_m = _safe_div(cost.get("trainable_param_count"), 1e6)
    sec = cost.get("step_time")
    vram = cost.get("peak_vram")
    opt_mb = _safe_div(cost.get("optimizer_state_bytes"), 1e6)
    return {
        "loss_improvement_per_mparam": _safe_div(improvement, param_m),
        "loss_improvement_per_second": _safe_div(improvement, sec),
        "loss_improvement_per_gb_vram": _safe_div(improvement, vram),
        "loss_improvement_per_optimizer_mb": _safe_div(improvement, opt_mb),
        "late_slope_per_mparam": _safe_div(late, param_m),
        "improvement_acceleration_per_mparam": _safe_div(impr_accel, param_m),
    }


def series_summary(series, *, with_log10_range: bool = False) -> dict:
    """Deterministic, null-safe, finite-only summary of ONE raw scalar series
    (gradient rms, optimizer distance, ...). Same series -> same summary. Slopes
    need >= 4 finite points; log10_range needs >= 2 strictly-positive points."""
    raw = series or []
    xs = _finite(raw)
    out: dict = {
        "finite_ratio": (len(xs) / len(raw)) if raw else None,
        "median": (median(xs) if xs else None),
        "last": (xs[-1] if xs else None),
        "min": (min(xs) if xs else None),
        "max": (max(xs) if xs else None),
        "early_slope": None,
        "late_slope": None,
    }
    if len(xs) >= 4:
        mid = len(xs) // 2
        out["early_slope"] = _ols_slope(xs[:mid])
        out["late_slope"] = _ols_slope(xs[mid:])
    if with_log10_range:
        pos = [x for x in xs if x > 0]
        out["log10_range"] = (
            (math.log10(max(pos)) - math.log10(min(pos))) if len(pos) >= 2 else None)
    return out


def layer_grad_summary(layer_series) -> dict:
    """Depth-invariant credit-assignment summary of the per-LAYER island grad
    RMS series (one list per step, one entry per inner lego layer). Pure +
    null-safe. Per-layer medians over the finite per-step values feed:
      * ``n_layers``          -- layers seen in the series (lego depth);
      * ``zero_layer_count``  -- layers with NO positive finite gradient signal
                                 (the "which gene is dead" signal);
      * ``min_share``/``max_share`` -- the live layers' share of the summed
                                 median RMS (depth 1 -> both 1.0);
      * ``cv``                -- coefficient of variation across live layers
                                 (imbalance: 0 = perfectly even).
    """
    steps = [s for s in (layer_series or []) if isinstance(s, (list, tuple))]
    out = {"n_layers": None, "zero_layer_count": None,
           "min_share": None, "max_share": None, "cv": None}
    if not steps:
        return out
    n_layers = max(len(s) for s in steps)
    per_layer: list[float | None] = []
    for i in range(n_layers):
        vals = _finite([s[i] for s in steps if len(s) > i])
        per_layer.append(median(vals) if vals else None)
    out["n_layers"] = n_layers
    out["zero_layer_count"] = sum(1 for v in per_layer if v is None or v <= 0.0)
    live = [v for v in per_layer if v is not None and v > 0.0]
    if not live:
        return out
    total = sum(live)
    out["min_share"] = min(live) / total
    out["max_share"] = max(live) / total
    mean = total / len(live)
    variance = sum((v - mean) ** 2 for v in live) / len(live)
    out["cv"] = (variance ** 0.5) / mean
    return out


def gate_summary(gate_series, *, boundary_tol: float = 1e-3) -> dict:
    """Summary of the learnable gate trajectory. boundary_hit_fraction is the
    share of gate values within ``boundary_tol`` of the 0 or 1 saturation bounds."""
    xs = _finite(gate_series)
    if not xs:
        return {"initial": None, "final": None, "absolute_change": None,
                "min": None, "max": None, "slope": None,
                "boundary_hit_fraction": None}
    span = max(1, len(xs) - 1)
    hits = sum(1 for x in xs if x <= boundary_tol or x >= 1.0 - boundary_tol)
    return {
        "initial": xs[0], "final": xs[-1], "absolute_change": abs(xs[-1] - xs[0]),
        "min": min(xs), "max": max(xs), "slope": (xs[-1] - xs[0]) / span,
        "boundary_hit_fraction": hits / len(xs),
    }


def all_features(tel: dict, *, broken: dict | None = None) -> dict:
    """The full derived feature block for one sample: trajectory summaries +
    cost-normalized ratios + gradient/optimizer/gate summaries. All are
    DETERMINISTIC functions of the raw series in ``tel`` (the source of truth),
    so re-deriving a stored row always yields the same features."""
    tf = trajectory_features(tel, broken=broken)
    cf = _cost_normalized(tf, tel.get("cost") or {})
    summaries = {
        "gradient_summary": series_summary(
            tel.get("island_grad_rms_series"), with_log10_range=True),
        "layer_grad_summary": layer_grad_summary(
            tel.get("island_layer_grad_rms_series")),
        "optimizer_distance_summary": series_summary(tel.get("xz_rel_dist_series")),
        "gate_summary": gate_summary(tel.get("gate_value_series")),
    }
    return {**tf, **cf, **summaries}
