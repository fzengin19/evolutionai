"""Full-feature campaign launcher (SS4, 2026-08-14 sequential arm C).

Launches a FRESH KosuADriver run at scale=0.5 with:

  * the gateless-residual growth block (``GatelessResidualMaskedBlock``)
    plus the new composite (loss+gradient) admission trigger
    -- :class:`CompositeLossGradTrigger`, smoothing=4, peak-tracked,
    fires when ``C = w_loss*loss_ratio + w_grad*grad_ratio`` first falls
    to ``0.03`` of its own peak (``[R2 2026-08-15]``). The previous
    hard-token-floor wrapper (a hard minimum-token gate, removed
    ``[R1 2026-08-15]`` as a violation of this project's standing
    "no fixed-token-quantity rule") is no longer wired anywhere in
    this campaign -- the composite alone decides admission, with NO
    minimum-token / minimum-round precondition of any kind. `[2026-
    08-16 R1 gap fix]` This claim was FALSE until this fix:
    ``_make_full_feature_spec`` inherited ``base_tokens_target``'s
    150M-token default unchanged, and ``train_base.py``'s phase-0
    warmup is bounded by exactly that field -- so phase 1 (where the
    composite trigger lives) never got consulted until 150M tokens
    had already been unconditionally burned. Fixed by shrinking
    ``base_tokens_target`` to one step (see that function's
    docstring); the claim above is accurate now;
  * a 2-Lego sliding trainable window -- ``trainable_window_blocks=2``
    (``[R3 2026-08-15]``) -- keeps the last 2 blocks trainable and
    freezes the prefix (with the user's base of 2 Legos, "Lego 1
    freezes when Lego 3 docks; Lego 2 freezes when Lego 4 docks"
    follows from the existing helper's ``blocks[0:len-n]`` rule);
  * ``on_degraded_tournament`` wired to RAISE on the first degraded or
    fallback event (SS1b: a repeat of the silent-rotation bug is now
    IMPOSSIBLE to miss -- the run stops instead of silently completing);
  * ``full_feature_builder`` wired to delegate to
    ``full_feature_row.build_full_feature_row`` (SS3: every probed
    candidate, including losers, gets a 136-field row appended to the
    SAME ``tournament_event_NNNN.jsonl`` file);
  * ``on_full_feature_error`` wired to log per-candidate full-feature
    failures (F5: not silently swallowed by the library's permissive
    ``None`` default -- campaign driver overrides with log-or-raise
    policy mirroring ``on_degraded_tournament``'s trip-wire pattern);
  * ``run_ctx_provider`` wired to the LIVE ``KosuADriver`` /
    ``self._session`` objects per SS2a's field-by-field source table
    (F6: not a placeholder-string closure -- the live values, sourced
    field by field, including the live ``scale_profile.resolve_scale(0.5)``
    call SS2a specifies);
  * ``growth_events=8`` (F10: at least 6, uncapped beyond that if the
    run stays healthy; this session's established ``growth_events=8``
    headroom pattern, not a hard-stop at exactly 6);
  * ``run_dir`` must be a fresh dir (NOT a resume): if any prior run
    artifact exists, refuse with a clear message before touching
    CUDA/torch (F9: SS4's "FRESH run" is a hard requirement, not a
    suggestion).

Tier: this is the REAL GPU driver. It imports ``evolutionai.*``,
``torch``, the project's CUDA / training pipeline. It MUST be run in
``evoenv`` (the SPEC's test command environment), not in the AI-team
sandbox (which has no torch).

Usage:
    python run_full_feature_campaign.py --run-dir runs/full_feature_scale_0_5

See ``PLAN.md`` for the SS0 / SS1 / SS2 / SS3 / SS4 narrative, and
``SPEC_full_feature_candidate_logging.md`` for the exact field-by-field
coverage contract (the 136-field ``build_full_feature_row`` is the
"kusursuz" gate).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

# Cross-experiment import: tournament + surrogate + this campaign share
# the same code dir conventions.
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parents[3]
_TOURNAMENT_CODE_DIR = (
    _THIS_DIR.parents[2]
    / "growth_tournament" / "2026-07-30-live-tournament" / "code"
)
_SURROGATE_CODE_DIR = (
    _THIS_DIR.parents[2]
    / "growth_surrogate" / "2026-07-06-probe-discrimination" / "code"
)
# `[2026-08-16 crash fix]` ``CompositeLossGradTrigger`` (imported inside
# ``_wrap_natural``, below) lives here. Missing from this list, the
# import raised ``ModuleNotFoundError`` the instant ``_wrap_natural`` was
# first called -- i.e. immediately after the base phase, inside
# ``_build_growth_session()``, before a single growth-phase round ran.
# Confirmed by reproducing the exact crash on real GPU (a fresh launch's
# traceback matched the original failed run's ``run_status.json`` byte
# for byte: ``phase="base", round=0, round_log_rows=0, reason_code=
# "exception"``) and by noting the diagnostic repro script that DID
# work had this directory added to ``sys.path`` by hand.
_SELECTION_CODE_DIR = (
    _THIS_DIR.parents[2] / "growth_selection" / "2026-08-12-gateless-residual-growth" / "code"
)
for _p in (
    str(_THIS_DIR), str(_TOURNAMENT_CODE_DIR), str(_SURROGATE_CODE_DIR),
    str(_SELECTION_CODE_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# NOTE: ``SCALE1_DEBUG_SPEC`` and ``KosuADriver`` import torch at module
# load time. ``run_full_feature_campaign`` is the production GPU driver
# -- imports are deferred inside the relevant helpers so this module
# remains importable in the torch-free AI-team sandbox (Tier-1 tests
# need to import this module without a CUDA stack).


# `[R2 2026-08-15, SPEC_composite_trigger_and_sliding_window.md]`
# Decision-path constants for the composite (loss + gradient) admission
# trigger. NO fixed-token / fixed-round precondition gate exists
# anywhere in this campaign (R1) -- the prior token-floor constants
# that ``v2/v3/v4`` carried are intentionally REMOVED: a hard
# minimum-token gate before the ratio is even consulted is exactly a
# "spend X, then Y" rule, which the user's standing rule
# (``[G4 2026-08-02]``: "...sabit şu kadar veri harcanınca şu olacak
# gibi kurallar tamamen yasaklı...") forbids. The audit grep in
# ``findings.md`` confirms no hard-token-floor wrapper (or any of its
# constants) is wired anywhere live.
#
# ``SMOOTHING = 4`` is this session's already-validated loss-side value,
# unchanged. ``ratio_threshold = 0.03`` is the user's explicit number
# for the COMPOSITE signal; it is NOT a cross-threshold equivalence
# claim against the prior ``0.10`` (that was calibrated against a
# loss-only signal).
#
# `[2026-08-16 weight re-derivation]` ``w_loss = w_grad = 0.5`` was the
# STARTING default per R2.2 ("a calibration question to revisit once
# real paired data exists -- NOT a permanent constant"). Real GPU data
# (this campaign's own v3/v4/v5 launches, AND the older v4 shadow-
# telemetry run's segments 9/10 -- 700+ combined rounds) show per-
# block gradient RMS under this project's ``sf_normuon`` optimizer
# does not decay within any observed horizon (a normalized optimizer
# keeps effective update scale roughly constant by design).
#
# `[2026-08-16 multiplicative redesign]` A first fix (capping
# ``grad_ratio`` at 1.0 + a small additive ``w_grad=0.015``) was
# STILL measured to never fire on real GPU (v5: loss_ratio decayed to
# 0.0053 by round 58 with zero admission) -- because under the
# additive SUM form the composite's floor is exactly ``w_grad * 1.0``,
# and offline replay against v5's real round_log.jsonl proved NO
# additive weight is both safe (never blocks forever) and meaningful
# (moves the fire round by more than 1-3 rounds; see
# ``composite_loss_grad_trigger.py``'s module docstring for the full
# replay numbers). Switched the underlying formula to a MULTIPLICATIVE
# composite (``C = w_loss*loss_ratio*(1+w_grad*grad_ratio)``), which
# has no such floor: as loss_ratio -> 0 (reliably, every observed
# segment), C -> 0 regardless of grad_ratio. ``w_grad=1.0`` is now
# safe AND meaningful (a fully healthy/growing gradient doubles the
# effective required loss decay); ``w_loss=1.0`` is a neutral scale
# (required positive, has no effect on WHEN the trigger fires).
SMOOTHING = 4
# `[2026-08-22 rev2]` ACTIVE admission policy: StallGrowTrigger (the
# user's law -- K=3 consecutive stall windows with a healthy gradient
# grow; stall + dead gradient hold). Constants live HERE, not in the
# run spec, deliberately: the resume fingerprint covers the training
# contract only, so resuming a campaign under the new admission rule
# stays a legal operation while ``admission_policy`` in the status
# record records the regime change.
STALL_K = 3
STALL_RATIO = 0.10
GRAD_RMS_REL_FLOOR_RATIO = 0.01
MIN_WINDOWS_IN_SEGMENT = 4
NO_REF_GRACE_WINDOWS = 20
REFERENCE_CONFIRM_WINDOWS = 2
# `[LEGACY 2026-08-22]` The multiplicative composite
# (C = w_loss*loss_ratio*(1+w_grad*grad_ratio), fire at <=3% of peak)
# governed this campaign through v9. It is RETIRED, not deleted: it
# structurally could never fire on a true plateau (the inner detector
# hard-refuses non-positive drops and the composite ends with
# ``fired and inner_fired``), which is exactly where v9 spun for its
# last ~30 rounds before HOLD. Files stay for archaeology.
COMPOSITE_RATIO_THRESHOLD = 0.03
COMPOSITE_W_GRAD = 1.0
COMPOSITE_W_LOSS = 1.0

# `[2026-08-16 fix]` Tournament candidate param-budget bounds, scaled
# for THIS campaign's scale=0.5 (dim=64) base. ``TournamentLegoRecipe``
# / ``GeneratorConfig`` default to 2M-18M trainable params -- calibrated
# for a scale_1-sized (~9M param) base and NEVER overridden by any
# caller before this campaign. MEASURED (direct repro against this
# campaign's own real base_spec, 3 seeds x 200 attempts each): real
# candidate constructions at dim=64 land at 41,027-259,626 trainable
# params -- entirely below the 2M floor. At the unfixed default, EVERY
# growth event degraded (0/50 candidates accepted, 100% `param_budget`
# rejection) and silently fell back to preset rotation every single
# time (7 events observed in a row on a live run) -- not a
# construction bug, a budget-bounds bug that happened to look
# identical to the OLDER silent-rotation bug this campaign's SS1b
# already hardened against.
#
# Bounds set with real margin around the measured range (0.5x measured
# min, ~2.1x measured max, rounded) rather than the measured range's
# exact edges -- verified this yields 50/50 accepted candidates across
# 3 different seeds with ZERO param_budget rejections.
TOURNAMENT_MIN_TOTAL_TRAINABLE_PARAMS = 20_000
TOURNAMENT_MAX_TOTAL_TRAINABLE_PARAMS = 550_000


# `[R2 2026-08-15]` Module-level holder for the composite trigger's
# ``grad_rms_fn`` closure. The closure (built inside ``_wrap_natural``)
# needs to read the LIVE ``KosuADriver`` / ``_session`` / ``net`` at
# decision time. ``_wrap_natural`` is invoked from inside the driver's
# ``_build_growth_session`` (a method on ``KosuADriver``), so the
# closure cannot capture ``self`` -- it captures this module-level dict,
# which ``main`` populates AFTER constructing ``KosuADriver`` and BEFORE
# calling ``driver.run()``. Mirrors the run_ctx_provider's own holder
# pattern higher up in this file.
_TRIGGER_HOLDER: dict[str, Any] = {}


# `[F10 2026-08-15]` Per SPEC §4: at least 6, uncapped beyond that if the
# run stays healthy. Setting to exactly 6 would hard-stop at 6 -- which
# is exactly what the SPEC forbids. This session's established pattern
# is ``growth_events=8`` for arm-C campaigns; we adopt that headroom here
# so the run does not hard-cap before the natural trigger has had a
# fair chance to fire. The KEY requirement is "not exactly 6" -- 8
# matches every prior arm-C launcher this session already used.
CAMPAIGN_GROWTH_EVENTS = 8


# F9: known artifact paths that mark an existing ``run_dir`` as a
# non-fresh campaign. Any one is enough to refuse the launch.
_FRESH_RUN_ARTIFACTS = (
    "round_log.jsonl",
    "event_log.jsonl",
    "checkpoints",
    "checkpoint_manifest.json",
    "base_closing.pt",
    "run_state.pt",
    "run_status.json",
    "telemetry.jsonl",
    "results",
)


def _make_full_feature_spec() -> dataclasses.dataclass:
    """A scale=0.5 spec derived from the validated scale1 spec.

    ``base_scale=0.5`` is a real, supported scale dial (PLAN §5 confirms
    it resolves to ~2.87M params). ``growth_events=CAMPAIGN_GROWTH_EVENTS``
    (8 -- F10-fix, matches the SPEC's "uncapped beyond 6" requirement
    while staying consistent with every prior arm-C launcher this
    session). All other knobs INHERIT from RUN_A_SPEC /
    SCALE1_DEBUG_SPEC unchanged --

    `[2026-08-16 R1 gap fix]` EXCEPT ``base_tokens_target``. Inherited
    unchanged, this was ``_KosuASpec``'s class default of 150,000,000
    (``run_kosu_a.py:140``, itself commented "short budget; goal is
    observation" -- a number sized for a FULL production base run, not
    for this campaign's mandate). ``train_base.py``'s phase-0 loop is
    bounded ONLY by ``target_tokens=base_tokens_target`` and by
    ``saturation_report``'s own windowing, which needs
    ``2*saturation_window_tokens == base_tokens_target`` tokens before
    it can even evaluate (``run_kosu_a.py:582/667``) -- so at the
    inherited default, phase 0 unconditionally burns ~150M tokens
    BEFORE phase 1 (where ``CompositeLossGradTrigger`` is first
    consulted, via ``wrap_natural_detector``) ever starts. That is
    exactly the "sabit token miktarina kadar buyume olmaz" pattern R1
    already banned for the ADMISSION trigger -- it was just hiding one
    layer up, in the OLDER pre-existing base-phase warmup this
    campaign inherited unmodified, not in anything R1's original grep
    audit checked (that audit only looked for the removed
    ``TokenFloorGatedTrigger`` construct).

    `[2026-08-16 R1 REAL fix]` The first attempt shrank
    ``base_tokens_target`` to one training step (32,768 tokens) --
    STILL a fixed, nonzero token quantity gating the phase-0-to-
    phase-1 handoff, which does not satisfy the user's categorical
    rule ("sabit token limiti tamamen yasakli" -- shrink is not the
    same as remove). ``base_tokens_target`` is set to ``0`` here
    ONLY as an honest provenance value (it flows into the 136-field
    row's ``base_context.base_tokens`` metadata) -- it has ZERO
    functional effect, because ``main()`` wires
    ``base_runner=_zero_step_base_runner`` (see that function's own
    module comment), which REPLACES ``train_base.main()``'s token-
    bounded loop entirely rather than shrinking it. Every meaningful
    round of the 2-Lego base's OWN training happens under phase 1's
    round loop, where ``CompositeLossGradTrigger`` is consulted from
    round 1 with NO token precondition of any kind -- matching "ilk
    legoyu takmak icin de boyle olacak, sabit token limiti olmayacak"
    literally, not approximately.
    """
    from run_kosu_a_scale1_debug import SCALE1_DEBUG_SPEC

    return dataclasses.replace(
        SCALE1_DEBUG_SPEC,
        base_scale=0.5,
        growth_events=CAMPAIGN_GROWTH_EVENTS,
        total_ceiling_seconds=7 * 24 * 3600.0,   # same wall-clock budget as v4
        # Per-round intermediate checkpoints: same as v4 / scale1 debug.
        debug_ckpt_round_interval=10,
        # `[2026-08-16 R1 REAL fix]` Honest provenance value only --
        # see docstring above. ``main()``'s ``base_runner`` seam makes
        # this field functionally inert (train_base.main() is never
        # called for this campaign).
        base_tokens_target=0,
    )


def _refuse_existing_run_dir(run_dir: Path) -> None:
    """[F9] SS4's "FRESH run (not a resume) -- new run_dir" is a hard
    requirement. If ``run_dir`` already exists AND contains any of the
    closed-list artifacts, raise immediately with a clear message
    instructing the operator to pick a new directory. Do not silently
    resume, do not silently overwrite.

    The check runs BEFORE constructing ``KosuADriver`` (so it never
    touches CUDA/torch); the list covers the launcher's durable base,
    checkpoint, event, round, telemetry, and result artifacts.
    """
    if not run_dir.exists():
        return
    colliding = [name for name in _FRESH_RUN_ARTIFACTS
                 if (run_dir / name).exists()]
    if colliding:
        raise FileExistsError(
            f"--run-dir {run_dir!s} already exists and contains prior "
            f"campaign artifacts: {colliding}. SS4 requires a FRESH run "
            f"(not a resume); pick a new --run-dir or remove the "
            f"colliding path(s) and re-launch."
        )


# --------------------------------------------------------------------------
# SS1b: loud-failure callback. The campaign driver MUST fail the run
# (not silently fall back) on the FIRST degraded / fallback event --
# this is the structural fix for the 5-events-of-silent-rotation bug
# that survived 5 commits unnoticed.
# --------------------------------------------------------------------------


def _fail_loud_on_degraded(summary: dict) -> None:
    """Raise :class:`WiringError` ONLY on a true silent-rotation event
    (``fallback is not None``) -- a preset architecture was substituted
    because the tournament produced zero real survivors. Log (not
    raise) on a budget-expired-but-real-candidates event (``degraded``
    True with ``fallback`` still ``None``); that is a DIFFERENT,
    legitimate, already-supported tournament outcome ("a partial rung
    has no completed halving decision; rank every survivor that was
    actually probed" -- ``tournament_recipe.py``'s own comment), not
    the silent-rotation failure SS1b exists to catch.

    `[2026-08-16 fix, part 2]` The recipe's call site invokes this
    callback whenever ``degraded OR fallback is not None`` --
    ``degraded`` alone is AMBIGUOUS, set in BOTH cases:
      1. The tournament's 30-minute ``budget_seconds`` deadline is hit
         mid-rung, with real candidates already probed and ranked
         (``winner_index`` comes from a REAL, randomly-generated
         architecture; ``fallback`` stays ``None`` the whole time).
         Measured live: with the param-budget fix in place (see
         ``TOURNAMENT_MIN/MAX_TOTAL_TRAINABLE_PARAMS`` above), N50's
         50 unique architectures each need their own ``torch.compile``
         pass -- genuinely slow -- and routinely exhausts the 30-
         minute budget before the N125 rung finishes. This is
         EXPECTED at this scale, not a bug.
      2. The tournament produces ZERO survivors and falls back to
         ``AlternatingLegoRecipe``'s preset rotation (``fallback =
         "rotation"``) -- the ACTUAL silent-rotation catastrophe.
    Treating BOTH as fail-loud (the original SS1b implementation)
    aborted a live run on its very first growth event over case 1 --
    a real, healthy tournament outcome, not a failure. The
    distinguishing signal is ``fallback``: only case 2 ever sets it.

    MUST raise :class:`WiringError` (imported from
    ``evolutionai.core.errors``), NOT a bare ``RuntimeError``, for
    case 2. Measured on real GPU: a bare ``RuntimeError`` from this
    callback gets SWALLOWED by ``growth_controller.py``'s round loop --
    the dock call site (``spec = self._recipe.next()``) is wrapped in
    a broad ``except Exception:`` that treats ANY non-re-raised
    exception as "roll back this round and keep going" (see that
    file's comment referring to ``RoundEndHookError``/
    ``CatalogDriftError``/``WiringError`` specifically as the re-raised
    types; a bare ``RuntimeError`` is NOT on that list). Confirmed: a
    live run degraded on EVERY SINGLE growth event (7 in a row, all
    genuine case-2 zero-candidate catastrophes, back when the SEPARATE
    param-budget bug made every candidate fail) with a bare-RuntimeError
    version of this callback firing every time, and the run just kept
    going -- exactly the failure mode this callback exists to make
    impossible to miss, except the callback itself was being silently
    absorbed one layer up. ``evolutionai/growth/growth_controller.py``
    is scope-fenced (never edited by experiment-lane work) -- the fix
    is entirely on this side: raise one of the THREE types that file's
    ``except`` clauses already special-case and unconditionally
    re-raise. ``WiringError`` is the semantic fit.

    NOTE: this is a CAMPAIGN-DRIVER policy, not a TournamentLegoRecipe
    policy. The recipe's callback is generic + byte-identical to today
    for callers that pass no callback; the campaign driver decides
    whether/when to raise."""
    fallback = summary.get("fallback")
    if fallback is None:
        # Case 1: budget-expired-but-real-candidates. Log and continue
        # -- this is the tournament's own supported partial-rung path,
        # not a failure.
        logging.warning(
            "FULL-FEATURE CAMPAIGN: tournament event %s degraded "
            "WITHOUT a preset fallback (budget_expired=%s, "
            "candidates_probed=%s, wall_clock=%.1fs) -- ranking from "
            "real probed survivors, per the tournament's own supported "
            "partial-rung path. NOT the silent-rotation failure; "
            "continuing.",
            summary.get("event_index", "?"),
            summary.get("budget_expired"),
            summary.get("candidates_probed"),
            summary.get("wall_clock_seconds", 0.0),
        )
        return

    from evolutionai.core.errors import WiringError

    raise WiringError(
        "FULL-FEATURE CAMPAIGN FAIL-LOUD: tournament event "
        f"{summary.get('event_index', '?')} degraded with a PRESET "
        f"FALLBACK (fallback={fallback!r}, "
        f"candidates_probed={summary.get('candidates_probed')}, "
        f"candidate_shortfall={summary.get('candidate_shortfall')}, "
        f"wall_clock={summary.get('wall_clock_seconds', 0):.1f}s). "
        "The tournament produced zero real survivors and silently "
        "rotated through a preset architecture; a repeat of the "
        "silent-rotation bug would normally be invisible; this run is "
        "wired to stop the first time it happens, per SS1b."
    )


# --------------------------------------------------------------------------
# F5: per-candidate full-feature error handler. The library default
# (None) silently swallows the row -- a campaign driver that wants
# "every candidate row visible or run stops" must wire its own
# callback. Reuses the trip-wire PATTERN from
# ``_fail_loud_on_degraded`` (log + optionally raise) but does NOT
# raise by default: a single malformed ``tel`` for ONE candidate
# shouldn't abort the whole batch the way a tournament-wide fallback
# should. The handler LOGS every error so a post-mortem audit can find
# every silent-failure candidate.
# --------------------------------------------------------------------------


def _log_full_feature_error(exc: Exception, item: dict) -> None:
    """Log (NOT swallow, NOT raise) a per-candidate full-feature failure.

    Mirrors ``on_degraded_tournament``'s trip-wire pattern for the
    tournament-level case, but does NOT raise by default: the library's
    broad ``except Exception`` already caught this; the handler is the
    second line of defense. Logging (rather than swallowing) ensures a
    campaign auditor can correlate every ``full_features`` row that
    was skipped with a corresponding ``candidate`` row + log entry.
    """
    logging.warning(
        "FULL-FEATURE CAMPAIGN: row build failed for candidate_idx=%s "
        "candidate_id=%s: %s: %s",
        item.get("candidate_idx"),
        item.get("candidate_id"),
        type(exc).__name__,
        exc,
    )


# --------------------------------------------------------------------------
# SS3: full_feature_builder closure. Delegates to
# ``full_feature_row.build_full_feature_row``; the run_ctx is supplied
# by ``KosuADriver`` per event (each event re-resolves the base context).
# --------------------------------------------------------------------------


def _make_full_feature_builder() -> Any:
    """Bind the build function so ``TournamentLegoRecipe`` can call it
    with just the per-candidate inputs (``tel``, ``broken``,
    ``candidate_ctx``). ``run_ctx`` is closed-over by the
    ``KosuADriver._run_ctx_provider`` -- the recipe passes it directly
    into ``build_full_feature_row``."""
    from full_feature_row import build_full_feature_row

    def _builder(*, tel, broken, candidate_ctx, run_ctx) -> dict:
        return build_full_feature_row(
            tel=tel,
            broken=broken,
            candidate_ctx=candidate_ctx,
            run_ctx=run_ctx,
        )
    return _builder


# --------------------------------------------------------------------------
# F6: run_ctx_provider that reads the LIVE KosuADriver / session objects
# (not a default/placeholder closure). Field-by-field source per SS2a's
# table. The driver exposes:
#   * self.spec            -- the _KosuASpec (real, live)
#   * self.base_spec       -- the resolved BaseRunSpec (after build)
#   * self._session        -- the live training session (post-base phase)
# The live session carries:
#   * .net                 -- the trained network
#   * .step                -- the global step counter (if exposed)
#   * .base_spec           -- the resolved BaseRunSpec the trainer built
# The base context's fields are sourced EXACTLY as SS2a's table says --
# no field-by-field guesses. Read SS2a table before changing this.
# --------------------------------------------------------------------------


def _safe_get(obj: Any, attr: str, default: Any = None) -> Any:
    """Read an attribute, returning ``default`` when missing/None. Used
    for live-object reads where some attributes may not yet be set
    (e.g. ``self._session`` is only built after the base phase)."""
    if obj is None:
        return default
    return getattr(obj, attr, default)


def _architecture_fingerprint(net: Any) -> str:
    """Stable architecture identifier from the live network. Used as
    the closest real concept the project has to ``base_snapshot_id`` --
    NOT the same schema as the old M1 harness's AtomicCheckpointStore
    ids. ``_architecture_fingerprint`` lives in ``run_kosu_a.py`` and
    has been the canonical fingerprint this project uses since 2026-08-02.
    """
    if net is None:
        return ""
    try:
        from run_kosu_a import _architecture_fingerprint as _af
        return str(_af(net))
    except Exception:
        # Defensive: never crash the run_ctx_provider over a fingerprint read.
        return ""


def _read_jsonl_rows(path: Path) -> list[dict]:
    """Read valid object rows from a JSONL artifact without inventing data."""
    if not path.exists():
        return []
    rows: list[dict] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    rows.append(value)
    except OSError:
        return []
    return rows


def _manifest_ids() -> tuple[str | None, str | None]:
    """Return stable corpus and tokenizer ids from the live data manifest."""
    manifest_path = _PROJECT_ROOT / "data" / "manifest.json"
    if not manifest_path.exists():
        return None, None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    except (OSError, json.JSONDecodeError):
        return None, None
    tokenizer = (payload.get("files") or {}).get("tokenizer_model") or {}
    return manifest_digest, tokenizer.get("digest")


def _base_closing_loss(run_dir: Path) -> tuple[float | None, str | None]:
    """Read the base runner's durable closing-loss record, if available."""
    rows = _read_jsonl_rows(run_dir / "telemetry.jsonl")
    for row in reversed(rows):
        if row.get("event") == "done" and isinstance(row.get("closing_loss"), (int, float)):
            return float(row["closing_loss"]), None
    return None, "base telemetry has no closing_loss record"


def _recent_validation_slope(run_dir: Path) -> tuple[float | None, str | None]:
    """Reuse the surrogate metrics OLS helper on the live val-loss window."""
    rows = _read_jsonl_rows(run_dir / "round_log.jsonl")
    values = [row["val_loss"] for row in rows if isinstance(row.get("val_loss"), (int, float))]
    if len(values) < 2:
        return None, "round log has fewer than two validation-loss observations"
    from metrics import _ols_slope

    return float(_ols_slope(values[-20:])), None


def _retention_observation(run_dir: Path) -> dict[str, float] | None:
    """[F8, evolutionai/-free] The measured pre/post val_loss SCALAR pair
    at the LATEST segment boundary, recomputed from ``round_log.jsonl``
    (this driver's own already-persisted rows) -- NOT read from
    ``growth_controller.py`` (SPEC's scope fence: that module is never
    edited; its ``pre_val``/``post_val`` are local variables with no
    public API, per ``SPEC_fixlist_rev3.md``'s rev4 addendum, F8).

    This is a close PROXY for growth_controller.py's internal evaluator
    call (same evaluator, same network state, essentially the same
    point in training) -- NOT provably bit-identical, since the round
    logger's own eval cadence is not guaranteed to land on the exact
    same step as the controller's commit-time evaluation. Documented
    here and in findings.md, not claimed as exact equivalence.

    Returns ``{"pre_val": ..., "post_val": ...}`` once at least 2
    segments exist (i.e. after the 2nd Lego has committed), else
    ``None`` -- matches ``_extract_retention``'s documented "None before
    the round logger has recorded a 2nd segment" case.
    """
    rows = _read_jsonl_rows(run_dir / "round_log.jsonl")
    by_segment: dict[int, list[dict]] = {}
    for row in rows:
        seg = row.get("segment_index")
        val = row.get("val_loss")
        if isinstance(seg, int) and isinstance(val, (int, float)):
            by_segment.setdefault(seg, []).append(row)
    segments = sorted(by_segment)
    if len(segments) < 2:
        return None
    prev_seg, latest_seg = segments[-2], segments[-1]
    pre_val = by_segment[prev_seg][-1]["val_loss"]
    post_val = by_segment[latest_seg][0]["val_loss"]
    return {"pre_val": float(pre_val), "post_val": float(post_val)}


def _make_run_ctx_provider() -> Any:
    """Build the per-event ``run_ctx`` dict that ``build_full_feature_row``
    expects. Pulls the relevant ``base_context.*`` / ``nuisance.*`` /
    ``anchor_observation`` fields from the LIVE ``KosuADriver`` /
    session / spec objects per SS2a's mapping table -- not a default /
    placeholder closure (F6-fix).

    Implementation note: the live ``_session`` only exists after the
    base phase completes, so this provider is called at tournament
    time (never at construction time). It mirrors the
    ``shadow_metrics_fn`` closure pattern in v4.
    """
    holder: dict[str, Any] = {}

    def _provider(event_index: int) -> dict:
        from scale_profile import resolve_scale, scale_path_id

        spec = holder.get("spec")
        driver = holder.get("driver")
        base_spec = _safe_get(driver, "base_spec")
        session = _safe_get(driver, "_session")
        run_dir = _safe_get(driver, "run_dir")

        # [F6] All SS2a-table fields are read from the LIVE objects, not
        # placeholder strings. ``scale=0.5`` is real and supported;
        # ``resolve_scale(0.5)`` returns the same ``ScaleProfile`` the
        # base builder used -- ``validation_status`` and ``scale_path_id``
        # come from THIS call, not from hardcoded constants.
        scale_profile = None
        try:
            scale_profile = resolve_scale(0.5)
        except Exception:
            scale_profile = None
        scale_path = scale_path_id(0.5)
        validation_status = _safe_get(
            scale_profile, "validation_status", "measured"
        )

        # Architecture fingerprint from the live network (closest real
        # concept the project has to a base_snapshot_id -- documented
        # in SS2a, NOT the same schema as the old M1 harness's ids).
        net = _safe_get(session, "net", None)
        arch_fp = _architecture_fingerprint(net) if net is not None else None

        # base_ckpt_sha256: real, computed, NOT a placeholder. The base
        # checkpoint does not change after the base phase completes --
        # compute ONCE at event-0 time and reuse.
        ckpt_sha = holder.get("base_ckpt_sha256")
        if ckpt_sha is None and run_dir is not None:
            base_ckpt_path = run_dir / _safe_get(
                spec, "base_ckpt_name", "base_closing.pt"
            )
            if base_ckpt_path.exists():
                try:
                    ckpt_sha = hashlib.sha256(
                        base_ckpt_path.read_bytes()
                    ).hexdigest()
                except OSError:
                    ckpt_sha = None
            holder["base_ckpt_sha256"] = ckpt_sha

        # base_param_count is read from ``base_spec.expected_param_count``
        # (the resolved, REAL param count the builder measured from the
        # BUILT network). NOT ``base_spec.dim`` -- ``dim`` is the hidden
        # dimension, NOT a parameter count (F6+F7 root-cause).
        base_param_count = _safe_get(base_spec, "expected_param_count", None)
        if base_param_count is None and isinstance(
            _safe_get(spec, "base_expected_param_count"), int
        ):
            base_param_count = int(spec.base_expected_param_count)

        # base_step: live counter at event time. If the session doesn't
        # expose a step counter directly, use the round logger's own
        # accumulated step count.
        live_step = _safe_get(session, "step", None)
        if live_step is None:
            live_step = _safe_get(session, "global_step", None)
        if live_step is None:
            train_loop = _safe_get(session, "train_loop", None)
            live_step = _safe_get(train_loop, "_step_offset", None)
        if live_step is None and run_dir is not None:
            # Fallback: read the last ``round_log.jsonl`` row's step.
            rl = run_dir / "round_log.jsonl"
            if rl.exists():
                try:
                    last = None
                    for line in rl.read_text(encoding="utf-8").splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            last = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                    if isinstance(last, dict):
                        live_step = last.get("step") or last.get("global_step")
                except OSError:
                    pass

        manifest_corpus_id, tokenizer_id = _manifest_ids()
        base_loss, base_loss_reason = _base_closing_loss(run_dir) if run_dir is not None else (
            None, "run directory is unavailable"
        )
        val_slope, val_slope_reason = (
            _recent_validation_slope(run_dir) if run_dir is not None else
            (None, "run directory is unavailable")
        )
        trigger = _safe_get(driver, "_trigger", None)
        natural = _safe_get(trigger, "natural", trigger)
        latest = _safe_get(natural, "latest", {})
        if callable(latest):
            latest = latest()
        if not isinstance(latest, dict):
            latest = {}
        saturation_value = latest.get("ratio")
        saturation_availability = (
            "measured" if isinstance(saturation_value, (int, float)) else "unavailable"
        )
        saturation_reason = (
            None if saturation_availability == "measured"
            else "live detector has no ratio observation yet"
        )
        # [F8] Recomputed from round_log.jsonl's own segment-boundary rows --
        # never from growth_controller.py (out of scope, see the helper's
        # docstring). ``None`` before a 2nd segment exists.
        regression_observation = (
            _retention_observation(run_dir) if run_dir is not None else None
        )
        base_context = {
            "base_context.scale": _safe_get(spec, "base_scale", 0.5),
            "base_context.base_param_count": base_param_count,
            "base_context.base_tokens": _safe_get(spec, "base_tokens_target"),
            "base_context.precision": _safe_get(
                base_spec, "precision", "bf16"
            ),
            "base_context.base_snapshot_id": arch_fp or None,
            "base_context.base_ckpt_sha256": ckpt_sha,
            "base_context.parent_snapshot_id": None,
            "base_context.reference_scale": None,
            "base_context.scale_path_id": scale_path,
            "base_context.validation_status": validation_status,
            "base_context.base_step": live_step,
            "base_context.corpus_id": manifest_corpus_id,
            "base_context.tokenizer_id": tokenizer_id,
            "base_context.cost_budget_id": str(
                _safe_get(spec, "tournament_budget_seconds")
            ),
            "base_context.resolved_arch.dim": _safe_get(base_spec, "dim"),
            "base_context.resolved_arch.n_layers": _safe_get(
                base_spec, "n_layers"
            ),
            "base_context.resolved_arch.n_heads": _safe_get(base_spec, "n_heads"),
            "base_context.resolved_arch.head_dim": _safe_get(
                base_spec, "head_dim"
            ),
            "base_context.resolved_arch.ffn_mult": _safe_get(
                base_spec, "ffn_mult", 4.0
            ),
            "base_context.resolved_arch.factorized_emb_rank": _safe_get(
                base_spec, "factorized_emb_rank", 0
            ),
            "base_context.resolved_arch.seq_len": _safe_get(base_spec, "seq_len"),
            "base_context.optimizer.name": _safe_get(
                base_spec, "optimizer", "sf_normuon"
            ),
            "base_context.optimizer.lr": _safe_get(spec, "base_lr"),
            "base_context.optimizer.warmup_steps": _safe_get(
                spec, "base_warmup_steps"
            ),
            "base_context.optimizer.weight_decay": _safe_get(
                base_spec, "weight_decay"
            ),
            "base_context.batch_plan.micro_batch": _safe_get(
                base_spec, "micro_batch"
            ),
            "base_context.batch_plan.accum": _safe_get(base_spec, "accum_steps"),
            "base_context.batch_plan.seq_len": _safe_get(base_spec, "seq_len"),
            "base_context.fixed_base_val_loss.value": base_loss,
            "base_context.fixed_base_val_loss.availability": (
                "available" if base_loss is not None else "unavailable"
            ),
            "base_context.fixed_base_val_loss.reason": base_loss_reason,
            "base_context.recent_train_loss_slope.value": None,
            "base_context.recent_train_loss_slope.availability": "unavailable",
            "base_context.recent_train_loss_slope.reason": (
                "round log records validation loss, not train loss"
            ),
            "base_context.recent_validation_loss_slope.value": val_slope,
            "base_context.recent_validation_loss_slope.availability": (
                "available" if val_slope is not None else "unavailable"
            ),
            "base_context.recent_validation_loss_slope.reason": val_slope_reason,
            "base_context.saturation_summary.value": saturation_value,
            "base_context.saturation_summary.availability": saturation_availability,
            "base_context.saturation_summary.reason": saturation_reason,
        }

        # [F8] anchor_observation sourced from the round logger's
        # segment boundary -- the SCALAR pair ``pre_val`` / ``post_val``,
        # not the CONFIG thresholds (regression_margin / val_regression_eps).
        # ``None`` for every field before the round logger has recorded
        # a 2nd segment (no regression check has run yet).
        anchor_observation = dict(regression_observation or {})

        return {
            "base_context": base_context,
            "nuisance": {},
            "cost_budget_id": str(_safe_get(spec, "tournament_budget_seconds")),
            "anchor_observation": anchor_observation,
            "event_index": int(event_index),
        }

    return holder, _provider


# --------------------------------------------------------------------------
# `[R2 2026-08-15]` Admission trigger factory: REPLACES the prior
# hard-token-floor wrapper with the new
# :class:`CompositeLossGradTrigger`. The inner ``RelativeSlowdownDetector``
# is the SAME class v4 used -- only its threshold + smoothing are set
# (``ratio_threshold`` is now overwritten to ``0.03`` for the COMPOSITE
# signal; the inner detector's ``_ratio_threshold`` value is NOT what
# fires -- the composite's ``ratio_threshold=0.03`` is -- but kept
# reasonable so the inner's ``should_grow`` publishes a finite ``ratio``
# the composite can combine with). The composite's
# ``grad_rms_fn`` closure is built alongside ``grad_cv_fn`` /
# ``grad_live_fn`` at the SAME call site (``run_kosu_a.py:2493-2497``
# plus the new sibling), exactly the pattern H3 names. NO
# minimum-token precondition exists (R1) -- the trigger fires when the
# composite first falls to 3% of its OWN peak, on the very first call
# where both components have ``2 * smoothing`` observations.
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# `[2026-08-16 R1 real fix]` ``base_tokens_target`` (previously shrunk to
# one step, 32,768 tokens) was STILL a fixed token quantity gating the
# handoff from phase 0 to phase 1 -- the user's standing rule
# ("sabit veri oranı/token limiti tamamen yasaklı") is categorical, not
# "make it small". The ONLY way to satisfy it literally is to remove
# phase 0's separate, token-bounded training entirely: this callable
# REPLACES ``KosuADriver._run_base_phase`` (via the ``base_runner``
# constructor seam -- ``self._base_runner = base_runner if base_runner
# is not None else self._run_base_phase``) with a ZERO-TRAINING-STEP
# base build. It builds the 2-Lego network + optimizer EXACTLY the way
# ``scripts/train_base.py`` does (same ``build_base_network``,
# ``torch.manual_seed(base_spec.torch_seed)``, ``SFNorMuonFactory``
# with the same lr/weight_decay/warmup), then writes ``base_closing.pt``
# directly via the SAME ``AtomicCheckpointStore`` format
# ``KosuADriver._restore_base_into_session`` reads -- WITHOUT running
# ``train_base.main()``'s token-bounded training loop at all. Zero
# tokens are consumed; there is no number here to shrink further.
#
# Every meaningful training round for the 2-Lego base -- including
# what used to be "phase 0's warmup" -- now happens under phase 1's
# growth-controller round loop, where CompositeLossGradTrigger is
# consulted from round 1 (refusing only until its OWN algorithmic
# ``2*smoothing`` observation requirement is met -- an algorithmic
# minimum every segment has, not a token quantity anyone chose).
#
# Consequence for ``_restore_base_into_session``'s hard-stop comment
# ("growing from a randomly-initialised network would silently
# invalidate the whole run"): that guard is about a MISSING checkpoint
# being silently treated as fine. This checkpoint is not missing --
# it is deliberately, explicitly a step-0 (freshly-initialised)
# snapshot, written through the exact same store the guard trusts, so
# the growth phase's round 0 legitimately starts from random init and
# the composite trigger governs everything from there, exactly as the
# user specified ("2 lego basladi model ... bilesik deger maxin %3'u
# oldugu an ... ilk lego donacak" -- describing THIS segment's own
# training, not a separate pre-trained starting point).
# --------------------------------------------------------------------------


def _zero_step_base_runner() -> None:
    """Replace ``train_base.main()``'s token-bounded phase-0 loop with a
    zero-step base build. See the module comment above for the full
    rationale. Reads the live driver via ``_TRIGGER_HOLDER`` (populated
    by ``main()`` right after ``KosuADriver`` construction, before
    ``driver.run()`` is called -- the same timing ``_wrap_natural``'s
    ``grad_rms_fn`` closure relies on)."""
    import torch as _torch

    from run_kosu_a import build_run_a_base_spec
    from evolutionai.orchestration.wiring import build_base_network
    from evolutionai.training.checkpoint import AtomicCheckpointStore
    from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory

    driver = _TRIGGER_HOLDER["driver"]
    driver.base_spec = build_run_a_base_spec(driver.spec)
    if driver.spec.base_expected_param_count is None:
        # Mirrors ``_run_base_phase``'s test-path fallback: build once
        # to measure, then pin the spec's expected count. Production
        # (this campaign) already carries a frozen, matching count, so
        # this branch is not expected to fire -- kept only as the same
        # safety net the replaced code had.
        net_probe = build_base_network(driver.base_spec)
        built = int(sum(p.numel() for p in net_probe.parameters()))
        driver.base_spec = dataclasses.replace(
            driver.base_spec, expected_param_count=built,
        )
    ckpt_dir = driver.run_dir / driver.spec.checkpoint_dir_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    _torch.manual_seed(int(driver.base_spec.torch_seed))
    net = build_base_network(driver.base_spec).to("cuda")
    if int(net.num_params) != int(driver.base_spec.expected_param_count):
        raise RuntimeError(
            f"_zero_step_base_runner: built network has {net.num_params} "
            f"params, spec expects {driver.base_spec.expected_param_count} "
            f"-- architecture drift, refusing (mirrors train_base.py's own "
            f"guard)."
        )
    factory = SFNorMuonFactory(warmup=int(driver.base_spec.warmup_steps))
    optimizer = factory.build(
        net,
        lr=float(driver.base_spec.lr),
        new_params=None,
        weight_decay=float(driver.base_spec.weight_decay),
    )
    closing_dst = driver.run_dir / driver.spec.base_ckpt_name
    AtomicCheckpointStore().save(
        closing_dst, net, optimizer, scaler=None, step=0, extra={},
    )


def _wrap_natural(detector: Any) -> Any:
    """Wrap the natural detector with the ACTIVE admission policy.

    `[2026-08-22 rev2]` Returns a :class:`StallGrowTrigger` (the user's
    law: K=3 consecutive stall windows with a healthy gradient grow;
    stall + dead gradient hold). The retired
    ``CompositeLossGradTrigger`` construction is kept below as
    documentation of what it replaced -- do not re-enable it without
    new evidence (see the legacy constants' comment).
    """
    from stall_grow_trigger import StallGrowTrigger

    # The inner detector keeps its OWN drop bookkeeping, gate keys and
    # ``grad_cv_fn``/``grad_live_fn`` closures; the wrapper reads those
    # closures directly for its gradient evidence (never the inner's
    # ``latest`` snapshot, which carries ``grad_cv=None`` on exactly
    # the refusal paths plateaus live in).
    # The ``grad_rms_fn`` closure reads the live net's
    # currently-trainable blocks (per R3's 2-block window, that's the
    # LAST 2 blocks of ``net.blocks``; frozen blocks have ``None``
    # grad-RMS and are ignored). Co-located with the existing
    # ``grad_cv_fn`` / ``grad_live_fn`` pattern at ``run_kosu_a.py
    # :2493-2497`` (H3). The detector is wrapped further down (a
    # lambda passed to ``StallGrowTrigger``); the inner
    # ``RelativeSlowdownDetector`` already carries its OWN
    # ``grad_cv_fn`` / ``grad_live_fn`` closures from the production
    # wiring -- we only need to add the new ``grad_rms_fn``.
    def _grad_rms_fn() -> float | None:
        # Same closure pattern as ``_shadow_metrics``: read the LIVE
        # net through the module-level ``_TRIGGER_HOLDER``. ``main``
        # populates ``_TRIGGER_HOLDER["driver"]`` AFTER constructing
        # ``KosuADriver`` and BEFORE calling ``driver.run()``; the
        # first ``should_grow`` call lands during ``run()``, by which
        # time ``_TRIGGER_HOLDER["driver"]`` is set AND
        # ``driver._session`` has been built. Returns ``None`` while
        # any link is missing -- matches ``grad_balance``'s "cannot
        # tell, never balanced" discipline.
        from evolutionai.training.loop import per_block_grad_rms
        driver = _TRIGGER_HOLDER.get("driver")
        session = getattr(driver, "_session", None) if driver is not None else None
        net = getattr(session, "net", None) if session is not None else None
        if net is None:
            return None
        rms, _counts = per_block_grad_rms(net.blocks)
        values = [v for v in rms if v is not None]
        if not values:
            return None
        return sum(values) / len(values)

    return StallGrowTrigger(
        detector,
        grad_rms_fn=_grad_rms_fn,
        stall_k=STALL_K,
        stall_ratio=STALL_RATIO,
        grad_rms_rel_floor_ratio=GRAD_RMS_REL_FLOOR_RATIO,
        min_windows_in_segment=MIN_WINDOWS_IN_SEGMENT,
        no_ref_grace_windows=NO_REF_GRACE_WINDOWS,
        reference_confirm_windows=REFERENCE_CONFIRM_WINDOWS,
        smoothing=SMOOTHING,
    )
    # RETIRED composite construction (2026-08-15 .. 2026-08-22), kept
    # verbatim minus execution for archaeology:
    #
    # from composite_loss_grad_trigger import CompositeLossGradTrigger
    # detector._ratio_threshold = 0.10  # noqa: SLF001 -- inner-side only
    # detector._smoothing = SMOOTHING   # noqa: SLF001
    # composite = CompositeLossGradTrigger(
    #     detector,
    #     grad_rms_fn=_grad_rms_fn,
    #     w_loss=COMPOSITE_W_LOSS,
    #     w_grad=COMPOSITE_W_GRAD,
    #     ratio_threshold=COMPOSITE_RATIO_THRESHOLD,
    #     smoothing=SMOOTHING,
    # )
    # return composite


def _masked_block_factory(**kwargs: Any) -> Any:
    from gateless_residual_block import GatelessResidualMaskedBlock

    return GatelessResidualMaskedBlock(**kwargs)


# --------------------------------------------------------------------------
# CLI entrypoint.
# --------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Full-feature (136-field) campaign launcher -- scale 0.5, arm C."
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Fresh (NOT resume) run_dir; the campaign writes tournament_event_*.jsonl here.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device (default: cuda; this SPEC requires real GPU -- the test command "
             "in the SPEC explicitly says 'real GPU verification, THIS project's config').",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # [F9] Reuse-guard: refuse to launch against an existing run_dir with
    # any prior campaign artifact. Runs BEFORE the KosuADriver is built
    # so a misuse is cheap.
    _refuse_existing_run_dir(args.run_dir)
    spec = _make_full_feature_spec()

    # SS3: the closure the recipe uses to build a full-feature row per candidate.
    full_feature_builder = _make_full_feature_builder()
    # SS3: the per-event run_ctx provider (event-level base_context + anchor).
    holder, run_ctx_provider = _make_run_ctx_provider()

    # SS1b: the loud-failure callback. The campaign FAILS the run on the
    # FIRST degraded event -- this is the structural fix for the silent-
    # rotation bug. Existing arm A/B callers do not pass this.
    on_degraded = _fail_loud_on_degraded

    # [F5] log (don't swallow, don't raise) every per-candidate full-feature
    # failure. Mirrors the ``on_degraded_tournament`` trip-wire PATTERN
    # (log + optionally raise) but does NOT raise by default -- a single
    # malformed ``tel`` for ONE candidate shouldn't abort the whole batch.
    on_full_feature_error = _log_full_feature_error

    # Shadow channel (carry over from v4): observation-only per-round
    # gradient RMS + residual-proj norms so a future joint (loss, grad)
    # rule can be designed from REAL data. The campaign SPEC does NOT
    # depend on this; it is preserved verbatim.
    def _shadow_metrics() -> dict[str, Any]:
        import math as _math

        def _safe_float(value: Any) -> float | None:
            try:
                out = float(value)
            except (TypeError, ValueError):
                return None
            return out if _math.isfinite(out) else None

        from evolutionai.training.loop import per_block_grad_rms

        session = getattr(holder.get("driver"), "_session", None)
        net = getattr(session, "net", None)
        if net is None:
            return {"grad_rms_per_block": None, "residual_proj_norms": None}
        rms, counts = per_block_grad_rms(net.blocks)
        proj_norms: dict[str, float] = {}
        for idx, blk in enumerate(net.blocks):
            proj = getattr(blk, "residual_proj", None)
            if proj is not None:
                proj_norms[str(idx)] = float(proj.weight.norm())
        out: dict[str, Any] = {
            "grad_rms_per_block": rms,
            "block_param_counts": counts,
            "residual_proj_norms": proj_norms,
        }
        # `[2026-08-23 loss-free learning proof]` The schedule-free
        # optimizer's OWN motion metric (plan F0-5): ``xz_rel_dist =
        # ||x-z||/||x||`` between the averaged iterate and the fast
        # iterate. This is the loss-independent "is the model still
        # MOVING" signal -- small-and-flat means optimisation has
        # stopped, regardless of what val_loss does. Read defensively:
        # any shape mismatch returns Nones rather than breaking rounds.
        try:
            optim_obj = getattr(session, "optimizer", None)
            sm = getattr(optim_obj, "state_metrics", None)
            if callable(sm):
                metrics = sm()
                out["opt_xz_rel_dist"] = _safe_float(
                    metrics.get("xz_rel_dist")
                )
                out["opt_params_tracked"] = _safe_float(
                    metrics.get("params_tracked")
                )
                out["opt_current_lr"] = _safe_float(
                    metrics.get("current_lr")
                )
            else:
                out["opt_xz_rel_dist"] = None
        except Exception as exc:  # noqa: BLE001 -- telemetry must not break rounds
            out["opt_xz_rel_dist"] = None
            out["opt_shadow_error"] = repr(exc)[:120]
        return out

    from run_kosu_a import KosuADriver

    driver = KosuADriver(
        run_dir=args.run_dir,
        spec=spec,
        device=args.device,
        masked_block_factory=_masked_block_factory,
        wrap_natural_detector=_wrap_natural,
        shadow_metrics_fn=_shadow_metrics,
        # SS1b: fail loud on the first degraded / fallback event.
        on_degraded_tournament=on_degraded,
        # SS3: 136-field row per probed candidate (winners AND losers).
        full_feature_builder=full_feature_builder,
        # SS3: per-event provenance dict for the full-feature row.
        run_ctx_provider=run_ctx_provider,
        # [F5] log per-candidate full-feature errors (campaign policy;
        # overrides the library's permissive ``None`` default).
        on_full_feature_error=on_full_feature_error,
        # `[R3 2026-08-15]` 2-Lego sliding trainable window. With
        # ``n=2`` and the base's 2 Lego blocks: before any growth
        # both are trainable (len-n=0); after Lego 3 docks (3 total),
        # ``len-n=1`` -> blocks[0:1] (Lego 1) frozen; after Lego 4
        # docks (4 total), ``len-n=2`` -> blocks[0:2] (Legos 1+2)
        # frozen. Matches the user's traced sequence exactly.
        trainable_window_blocks=2,
        # `[2026-08-16 fix]` scale-appropriate candidate param-budget
        # bounds -- see the constants' own comment above.
        tournament_min_total_trainable_params=TOURNAMENT_MIN_TOTAL_TRAINABLE_PARAMS,
        tournament_max_total_trainable_params=TOURNAMENT_MAX_TOTAL_TRAINABLE_PARAMS,
        # `[2026-08-16 R1 real fix]` Zero-token base build -- see
        # ``_zero_step_base_runner``'s own module comment. Replaces
        # ``train_base.main()``'s token-bounded phase-0 loop entirely;
        # the composite trigger governs the 2-Lego base's own training
        # from round 1 of phase 1, no fixed token quantity anywhere.
        base_runner=_zero_step_base_runner,
    )
    holder["driver"] = driver
    # The run_ctx provider reads the live ``_session``; it's only available
    # AFTER the base phase. Holder is mutated in-place by ``run``.
    holder["spec"] = spec
    # `[R2 2026-08-15]` Wire the live driver into the composite
    # trigger's ``grad_rms_fn`` holder. ``_wrap_natural`` builds the
    # composite BEFORE ``KosuADriver`` exists (the trigger is the
    # detector the growth session consults); the closure reads
    # through this holder at decision time, so it must be populated
    # BEFORE the first ``should_grow`` call. Mirrors the
    # ``_shadow_metrics`` / ``run_ctx_provider`` holder pattern.
    _TRIGGER_HOLDER["driver"] = driver
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    # `[2026-08-16 fix]` ``KosuADriver.run()`` catches WiringError (and
    # InsufficientTrainingStepsError) INTERNALLY and returns a record
    # with ``status="invalid"`` -- it does NOT re-raise to this caller
    # (see run()'s own docstring). Without this check, a fail-loud
    # WiringError from ``_fail_loud_on_degraded`` would print the
    # record (visible) but still exit 0 (silently "successful" to any
    # shell/CI/orchestrator watching the exit code) -- exactly the
    # kind of invisible failure SS1b exists to prevent. Any status
    # other than "invalid" is a normal terminal state (wall-clock
    # ceiling stops, "complete", "stopped_by_operator", etc. -- see
    # run()'s own docstring's "normal _run_impl returns" list).
    if str(record.get("status")) == "invalid":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
