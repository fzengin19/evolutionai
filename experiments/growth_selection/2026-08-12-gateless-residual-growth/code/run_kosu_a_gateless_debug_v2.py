"""Gateless additive-residual growth: FRESH restart with a stricter
admission policy (2026-08-12, arm C "v2").

The first gateless run (``runs/kosu_a_gateless_debug``) proved the
frozen-reference detector bug (fixed this session, see
``relative_slowdown_detector.py``) and, once fixed, committed 2 more
Legos in rapid succession (12-13 rounds / ~110M tokens each) for
near-noise-floor loss gains (0.00019 and 0.00167, against the 1st
Lego's 0.05620 over 469 rounds / 4.4B tokens). The user's read,
verified against the numbers: with the DEFAULT ``ratio_threshold=0.30``,
a segment's own peak improvement rate is already tiny once the model
is this close to converged, so "decayed to 30% of a tiny number" is
satisfied almost immediately -- the 2nd and 3rd Legos never got a
training investment comparable to the 1st Lego's, so their outcomes
are not a fair test of "does growth keep paying off through 3-4
Legos". That run is not directly comparable across its own Legos and
is retired as a diagnostic (not deleted -- ``runs/kosu_a_gateless_debug``
stays as the record that found and exercised the detector bug).

This is a FRESH run (new ``run_dir``, base phase restarts from
step 0 -- NOT a resume of the retired run) with two admission changes:

  1. ``ratio_threshold``: 0.30 -> 0.10. Requires a segment's rate to
     decay further (to 10% of its own peak, not 30%) before firing --
     a stricter bar on the RELATIVE signal.
  2. A NEW hard floor via ``TokenFloorGatedTrigger``
     (``token_floor_trigger.py``, this same folder): refuses to even
     consult the ratio until a MINIMUM absolute token budget has been
     trained in the current segment, sized at ~250 tokens per added
     parameter using the 1st gateless run's own measured Lego size
     (6,197,383 added params) as the representative size for this
     tournament pool -- see that file's docstring for the full
     reasoning and the honest caveat that this is an approximation,
     not a live per-Lego parameter count.

Ceilings widened so neither cuts the run off before the (now much
stricter) admission policy would naturally saturate:
``growth_events`` 2 -> 8, ``total_ceiling_seconds`` 16h -> 7 days.
``debug_ckpt_round_interval=10`` (inherited, unchanged) keeps the
same per-10-round intermediate checkpoints the 1st run's
``residual_proj`` weight-norm analysis used.

Batch size (``micro_batch``/``accum_steps``) is INTENTIONALLY left at
the autofit-determined values (46 / 16), not doubled/halved as
separately discussed. Investigated and deliberately deferred: the
effective batch (``micro_batch * accum_steps * seq_len``) is a fixed,
LR-calibrated contract (`scaled_lego_base.py`'s
``build_scaled_lego_base_spec`` -- autofit is capped at exactly this
effective batch and snaps micro_batch DOWN to the largest VRAM-safe
divisor; 46 was already that choice under
``BaseRunSpec.autofit_target_vram_gb`` (14.0 GB), which is a
project-wide default (``evolutionai/config/base_run.py``), not a
field this experiment's spec can override without either (a) editing
shared production config (against this project's DI/composition-root
convention, PLAN_EVOLUTIONAI_REBUILD.md SS3.8) or (b) risking an
untested OOM mid-run on a multi-day job (the autofit prober's target
already accounts for tournament-candidate-probing overhead, which is
why 46 was picked even with ``autofit_micro_batch_high=256`` already
well above the un-tried 92). Left as a follow-up, not force-guessed.

Usage: python run_kosu_a_gateless_debug_v2.py --run-dir <NEW dir>
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

_GROWTH_TOURNAMENT_CODE_DIR = (
    Path(__file__).resolve().parents[3]
    / "growth_tournament" / "2026-07-30-live-tournament" / "code"
)
if str(_GROWTH_TOURNAMENT_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_GROWTH_TOURNAMENT_CODE_DIR))

from run_kosu_a_scale1_debug import SCALE1_DEBUG_SPEC  # noqa: E402
from run_kosu_a import KosuADriver  # noqa: E402
from relative_slowdown_detector import RelativeSlowdownDetector  # noqa: E402

from gateless_residual_block import GatelessResidualMaskedBlock  # noqa: E402
from token_floor_trigger import TokenFloorGatedTrigger  # noqa: E402

# ---- admission policy: stricter ratio + hard token floor ----
NEW_RATIO_THRESHOLD = 0.10  # was DEFAULT_RATIO_THRESHOLD = 0.30

# ~250 tokens/added-param, using the 1st gateless run's own measured
# Lego size (16,089,059 total post-1st-commit - 9,891,676 base =
# 6,197,383 added params) as the representative size for this pool.
_TOKENS_PER_PARAM_FLOOR = 250
_REPRESENTATIVE_ADDED_PARAMS = 6_197_383
MIN_TOKENS_FLOOR = _TOKENS_PER_PARAM_FLOOR * _REPRESENTATIVE_ADDED_PARAMS  # ~1.549B

# tokens_per_round = micro_batch * accum_steps * seq_len * train_steps_per_round.
# Measured directly from the 1st run's own launch log
# (micro_batch=46, accum_steps=16, seq_len=256 -> 188,416 tok/step)
# times train_steps_per_round=50 -- see the module docstring for why
# this run keeps the same autofit-determined batch geometry.
_TOKENS_PER_STEP = 188_416
_TRAIN_STEPS_PER_ROUND = 50
TOKENS_PER_ROUND = _TOKENS_PER_STEP * _TRAIN_STEPS_PER_ROUND

GATELESS_DEBUG_SPEC_V2 = dataclasses.replace(
    SCALE1_DEBUG_SPEC,
    growth_events=8,
    total_ceiling_seconds=7 * 24 * 3600.0,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    def _factory(**kwargs: object) -> GatelessResidualMaskedBlock:
        return GatelessResidualMaskedBlock(**kwargs)

    def _wrap_natural(detector: RelativeSlowdownDetector) -> TokenFloorGatedTrigger:
        # Mutate the already-constructed, correctly-bound detector's
        # threshold (its grad_cv_fn/grad_live_fn closures are bound to
        # the live session inside ``_build_growth_session`` -- this
        # experiment cannot reconstruct that binding itself, so it
        # steers the SAME instance via its own modular knob, exactly
        # the "engine's own hooks, driven in-process from the
        # experiment's code" pattern this project's A/B convention
        # calls for). Private-attribute access is the seam's intended
        # use here, not a workaround: ``ratio_threshold`` has no other
        # post-construction setter, and adding one to production code
        # for a single experiment's benefit would be knob creep.
        detector._ratio_threshold = NEW_RATIO_THRESHOLD  # noqa: SLF001
        return TokenFloorGatedTrigger(
            detector,
            tokens_per_round=TOKENS_PER_ROUND,
            min_tokens_floor=MIN_TOKENS_FLOOR,
        )

    driver = KosuADriver(
        run_dir=args.run_dir,
        spec=GATELESS_DEBUG_SPEC_V2,
        device="cuda",
        masked_block_factory=_factory,
        wrap_natural_detector=_wrap_natural,
    )
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
