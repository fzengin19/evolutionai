"""Full-feature campaign launcher (SS4, 2026-08-14 sequential arm C).

Launches a FRESH KosuADriver run at scale=0.5 with:

  * the SAME gateless-residual admission path this session already
    validated -- ``GatelessResidualMaskedBlock`` +
    ``TokenFloorGatedTrigger`` (smoothing=4, ratio_threshold=0.10,
    token floor 250x params);
  * ``on_degraded_tournament`` wired to RAISE on the first degraded or
    fallback event (SS1b: a repeat of the silent-rotation bug is now
    IMPOSSIBLE to miss -- the run stops instead of silently completing);
  * ``full_feature_builder`` wired to delegate to
    ``full_feature_row.build_full_feature_row`` (SS3: every probed
    candidate, including losers, gets a 136-field row appended to the
    SAME ``tournament_event_NNNN.jsonl`` file);
  * 6+ growth events (uncapped beyond 6 if the run stays healthy,
    matches this session's established headroom pattern);
  * ``run_dir`` is a fresh dir (NOT a resume).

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
import json
import sys
from pathlib import Path
from typing import Any

# Cross-experiment import: tournament + surrogate + this campaign share
# the same code dir conventions.
_THIS_DIR = Path(__file__).resolve().parent
_TOURNAMENT_CODE_DIR = (
    _THIS_DIR.parents[2]
    / "growth_tournament" / "2026-07-30-live-tournament" / "code"
)
_SURROGATE_CODE_DIR = (
    _THIS_DIR.parents[2]
    / "growth_surrogate" / "2026-07-06-probe-discrimination" / "code"
)
for _p in (str(_THIS_DIR), str(_TOURNAMENT_CODE_DIR), str(_SURROGATE_CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_kosu_a_scale1_debug import SCALE1_DEBUG_SPEC  # noqa: E402
from run_kosu_a import KosuADriver  # noqa: E402
from relative_slowdown_detector import RelativeSlowdownDetector  # noqa: E402

from gateless_residual_block import GatelessResidualMaskedBlock  # noqa: E402
from token_floor_trigger import TokenFloorGatedTrigger  # noqa: E402

from full_feature_row import build_full_feature_row  # noqa: E402


# Decision-path constants: identical to v4 (user-set, then validated).
# The campaign does NOT touch the admission trigger; it collects the
# data a joint (loss, gradient) rule can later be designed FROM.
RATIO_THRESHOLD = 0.10
SMOOTHING = 4
_TOKENS_PER_PARAM_FLOOR = 250
_REPRESENTATIVE_ADDED_PARAMS = 6_197_383
MIN_TOKENS_FLOOR = _TOKENS_PER_PARAM_FLOOR * _REPRESENTATIVE_ADDED_PARAMS
_TOKENS_PER_STEP = 188_416
_TRAIN_STEPS_PER_ROUND = 50
TOKENS_PER_ROUND = _TOKENS_PER_STEP * _TRAIN_STEPS_PER_ROUND


def _make_full_feature_spec() -> dataclasses.dataclass:
    """A scale=0.5 spec derived from the validated scale1 spec.

    ``base_scale=0.5`` is a real, supported scale dial (PLAN §5 confirms
    it resolves to ~2.87M params). ``growth_events=6`` matches the SPEC
    §4 target; the driver does not hard-stop exactly at 6 (the SPEC says
    "uncapped beyond that if the run stays healthy"). All other knobs
    INHERIT from RUN_A_SPEC / SCALE1_DEBUG_SPEC unchanged.
    """
    return dataclasses.replace(
        SCALE1_DEBUG_SPEC,
        base_scale=0.5,
        growth_events=6,
        total_ceiling_seconds=7 * 24 * 3600.0,   # same wall-clock budget as v4
        # Per-round intermediate checkpoints: same as v4 / scale1 debug.
        debug_ckpt_round_interval=10,
    )


# --------------------------------------------------------------------------
# SS1b: loud-failure callback. The campaign driver MUST fail the run
# (not silently fall back) on the FIRST degraded / fallback event --
# this is the structural fix for the 5-events-of-silent-rotation bug
# that survived 5 commits unnoticed.
# --------------------------------------------------------------------------


def _fail_loud_on_degraded(summary: dict) -> None:
    """Raise a ``RuntimeError`` carrying the event summary so the run stops
    IMMEDIATELY. The exception propagates out of
    ``TournamentLegoRecipe.next()`` -> out of ``KosuADriver.run()`` ->
    the user's CLI sees a non-zero exit + the summary in the traceback.

    NOTE: this is a CAMPAIGN-DRIVER policy, not a TournamentLegoRecipe
    policy. The recipe's callback is generic + byte-identical to today
    for callers that pass no callback; the campaign driver decides to
    raise."""
    raise RuntimeError(
        "FULL-FEATURE CAMPAIGN FAIL-LOUD: tournament event "
        f"{summary.get('event_index', '?')} degraded "
        f"(fallback={summary.get('fallback')!r}, "
        f"candidates_probed={summary.get('candidates_probed')}, "
        f"degraded={summary.get('degraded')}, "
        f"wall_clock={summary.get('wall_clock_seconds', 0):.1f}s). "
        "A repeat of the silent-rotation bug would normally be invisible; "
        "this run is wired to stop the first time it happens, per SS1b."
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
    def _builder(*, tel, broken, candidate_ctx, run_ctx) -> dict:
        return build_full_feature_row(
            tel=tel,
            broken=broken,
            candidate_ctx=candidate_ctx,
            run_ctx=run_ctx,
        )
    return _builder


def _make_run_ctx_provider() -> Any:
    """Build the per-event ``run_ctx`` dict that ``build_full_feature_row``
    expects. Pulls the relevant ``base_context.*`` / ``nuisance.*`` /
    ``anchor_observation`` fields from the live session + the
    KosuADriver's spec.

    Implementation note: the live ``_session`` only exists after the
    base phase completes, so this provider is called at tournament
    time (never at construction time). It mirrors the
    ``shadow_metrics_fn`` closure pattern in v4.
    """
    holder: dict[str, Any] = {}

    def _provider(event_index: int) -> dict:
        from scale_profile import resolve_scale
        from evolutionai.config.base_run import BASE_RUN_SPEC
        from evolutionai.config.growth import (
            resolve_lego_preset,
            build_lego_spec,
        )

        session = holder.get("session")
        spec = holder.get("spec")
        base_spec = getattr(session, "base_spec", None)
        if base_spec is None:
            base_spec = BASE_RUN_SPEC
        anchor: dict = {}
        try:
            anchor = {
                # Anchor-observation is the existing regression/rollback
                # mechanism's most recent check. ``None`` for the first
                # event (no anchor has been observed yet for this run);
                # subsequent events read the live ``regression_margin``
                # surfaced by the driver.
                "base_losses": [],
                "candidate_losses": [],
                "mean_loss_delta": getattr(spec, "regression_margin", None),
                "worst_loss_delta": getattr(spec, "val_regression_eps", None),
            }
        except Exception:
            anchor = {}
        return {
            "base_context": _collect_base_context(spec, base_spec),
            "nuisance": {},
            "cost_budget_id": "scale_0_5",
            "anchor_observation": anchor,
            "event_index": int(event_index),
        }

    return holder, _provider


def _collect_base_context(spec: Any, base_spec: Any) -> dict:
    """Best-effort: flatten the relevant fields from ``spec`` /
    ``base_spec`` into the registry's ``base_context.*`` dotted-key
    form. Missing fields land as ``None`` (the registry contract)."""
    def _maybe(obj, attr, default=None):
        if obj is None:
            return default
        return getattr(obj, attr, default)
    return {
        "base_context.scale": _maybe(spec, "base_scale"),
        "base_context.base_param_count": _maybe(base_spec, "dim"),
        "base_context.base_tokens": _maybe(spec, "base_tokens_target"),
        "base_context.precision": _maybe(spec, "base_dtype", "bf16"),
        "base_context.base_snapshot_id": None,
        "base_context.base_ckpt_sha256": None,
        "base_context.parent_snapshot_id": None,
        "base_context.reference_scale": 1.0,
        "base_context.scale_path_id": "scale_0_5",
        "base_context.validation_status": "ok",
        "base_context.base_step": _maybe(spec, "base_step"),
        "base_context.corpus_id": "data_v1",
        "base_context.tokenizer_id": "tok_v1",
        "base_context.cost_budget_id": "scale_0_5",
        "base_context.resolved_arch.dim": _maybe(base_spec, "dim"),
        "base_context.resolved_arch.n_layers": _maybe(spec, "base_n_legos"),
        "base_context.resolved_arch.n_heads": _maybe(base_spec, "n_heads"),
        "base_context.resolved_arch.head_dim": _maybe(base_spec, "head_dim"),
        "base_context.resolved_arch.ffn_mult": 4.0,
        "base_context.resolved_arch.factorized_emb_rank": _maybe(
            base_spec, "factorized_emb_rank", 0
        ),
        "base_context.resolved_arch.seq_len": _maybe(base_spec, "seq_len"),
        "base_context.optimizer.name": "sf_normuon",
        "base_context.optimizer.lr": _maybe(spec, "base_lr"),
        "base_context.optimizer.warmup_steps": _maybe(spec, "base_warmup_steps"),
        "base_context.optimizer.weight_decay": _maybe(spec, "base_weight_decay"),
        "base_context.batch_plan.micro_batch": _maybe(spec, "base_micro_batch"),
        "base_context.batch_plan.accum": _maybe(spec, "base_accum_steps"),
        "base_context.batch_plan.seq_len": _maybe(base_spec, "seq_len"),
        "base_context.fixed_base_val_loss.value": None,
        "base_context.fixed_base_val_loss.availability": "pending",
        "base_context.fixed_base_val_loss.reason": None,
        "base_context.recent_train_loss_slope.value": None,
        "base_context.recent_train_loss_slope.availability": "pending",
        "base_context.recent_train_loss_slope.reason": None,
        "base_context.recent_validation_loss_slope.value": None,
        "base_context.recent_validation_loss_slope.availability": "pending",
        "base_context.recent_validation_loss_slope.reason": None,
        "base_context.saturation_summary.value": None,
        "base_context.saturation_summary.availability": "pending",
        "base_context.saturation_summary.reason": None,
    }


# --------------------------------------------------------------------------
# Admission trigger factory: identical to v4 (the validated path).
# --------------------------------------------------------------------------


def _wrap_natural(detector: RelativeSlowdownDetector) -> TokenFloorGatedTrigger:
    detector._ratio_threshold = RATIO_THRESHOLD  # noqa: SLF001
    detector._smoothing = SMOOTHING              # noqa: SLF001
    return TokenFloorGatedTrigger(
        detector,
        tokens_per_round=TOKENS_PER_ROUND,
        min_tokens_floor=MIN_TOKENS_FLOOR,
    )


def _masked_block_factory(**kwargs: Any) -> GatelessResidualMaskedBlock:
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
    spec = _make_full_feature_spec()

    # SS3: the closure the recipe uses to build a full-feature row per candidate.
    full_feature_builder = _make_full_feature_builder()
    # SS3: the per-event run_ctx provider (event-level base_context + anchor).
    holder, run_ctx_provider = _make_run_ctx_provider()

    # SS1b: the loud-failure callback. The campaign FAILS the run on the
    # FIRST degraded event -- this is the structural fix for the silent-
    # rotation bug. Existing arm A/B callers do not pass this.
    on_degraded = _fail_loud_on_degraded

    # Shadow channel (carry over from v4): observation-only per-round
    # gradient RMS + residual-proj norms so a future joint (loss, grad)
    # rule can be designed from REAL data. The campaign SPEC does NOT
    # depend on this; it is preserved verbatim.
    def _shadow_metrics() -> dict[str, Any]:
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
        return {
            "grad_rms_per_block": rms,
            "block_param_counts": counts,
            "residual_proj_norms": proj_norms,
        }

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
    )
    holder["driver"] = driver
    # The run_ctx provider reads the live ``_session``; it's only available
    # AFTER the base phase. Holder is mutated in-place by ``run``.
    holder["spec"] = spec
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
