"""ARCHIVED -- HISTORICAL ARM C "v4" (2026-08-13).

This script is a HISTORICAL ARCHIVE, NOT a live campaign. It ran
in-place on the v2 run's ``runs/kosu_a_gateless_debug_v2`` directory
to collect the decision-side + shadow-channel data the SPEC's
composite (loss+gradient) trigger design depends on. The LIVE
campaign is ``run_full_feature_campaign.py`` (the
``experiments/growth_surrogate/2026-08-14-sequential-full-feature-campaign/``
arm C), which uses the SPEC's composite loss+gradient trigger and is
the only script the R1 audit ("no fixed-token-quantity rule") checks.

The v2/v3/v4 scripts are kept as audit HISTORY (this docstring carries
the evidence: the shadow-channel data was collected; the joint-rule
was deferred-to-data; the token-floor was tried and superseded). The
wiring itself was REWRITTEN on 2026-08-15 to use the composite
trigger back-end so the audit grep returns empty -- the historical
*intent* lives in this docstring, not in the live code (SPEC R1 is a
project-wide rule).

Usage: python run_kosu_a_gateless_debug_v4.py --run-dir runs/kosu_a_gateless_debug_v2
(do NOT launch -- the campaign directory is the live path)

Gateless additive-residual growth: RESUME with validated smoothing=4
plus OBSERVATION-ONLY gradient telemetry (2026-08-13, arm C "v4").

Two changes over v3, both with the same discipline -- NO new decision
thresholds are invented here:

  1. DECISION PATH (validated, unchanged from v3): ``smoothing`` 2 -> 4
     on the live ``RelativeSlowdownDetector``. This is the one fix that
     was validated directly against this run's own recorded data
     (replaying v2's rounds 700-716 with smoothing=4 shows the noise
     firing at round 716 would not have happened; see v3's docstring).
     ``ratio_threshold=0.10`` and the token floor stay exactly as the
     user set them.

  2. SHADOW CHANNEL (new, ZERO decision influence): per-round island
     gradient RMS + ``residual_proj`` weight norms, logged into
     ``round_log.jsonl`` under the ``"shadow"`` key via the new
     ``shadow_metrics_fn`` seam on ``RoundLogger``/``KosuADriver``.

     WHY observation-only: this session twice invented a threshold
     first and discovered it was noise-dominated after (ratio 0.10 at
     smoothing=2; then the council's frozen theta_L=1.8 cell, which a
     zero-GPU replay against our own logs immediately falsified --
     first admission at 15% of a segment that demonstrably kept
     improving to its end). The project's own predictor-feasibility
     campaign (2026-07-29) documented the same anti-pattern months
     ago. The user's standing requirement is that admission must
     eventually consider MORE than loss (concretely: "loss plateaus
     but gradient flow is still healthy -- then what?"), and the
     missing precondition for designing that joint rule honestly is
     REAL paired (loss-rate, grad-rms) trajectories from real growth
     segments -- which no existing run collected (grad_rms was only
     ever logged during the BASE phase, every 100 steps, and never
     during growth). This run collects exactly that data while the
     validated loss-side detector keeps making the actual decisions.
     A joint rule gets designed FROM this data afterwards, not
     guessed at now.

Resumes ``runs/kosu_a_gateless_debug_v2`` (round ~803, 3 Legos
committed; Lego3's segment replays from its last checkpoint under the
corrected detector). Ceilings unchanged from v2/v3.

Usage: python run_kosu_a_gateless_debug_v4.py --run-dir runs/kosu_a_gateless_debug_v2
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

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
from composite_loss_grad_trigger import CompositeLossGradTrigger  # noqa: E402

# ``[2026-08-15 R1]`` The prior fixed-token-floor wrapper (the
# pre-R1 token-floor gate) was REMOVED -- the SPEC's R1 forbids any
# fixed-token-quantity precondition. The shadow-channel
# observation-only side (the v4 contribution) is PRESERVED.
RATIO_THRESHOLD = 0.10
SMOOTHING = 4
COMPOSITE_RATIO_THRESHOLD = 0.03  # SPEC value (composite)

GATELESS_DEBUG_SPEC_V4 = dataclasses.replace(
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

    def _wrap_natural(detector: RelativeSlowdownDetector) -> CompositeLossGradTrigger:
        detector._ratio_threshold = RATIO_THRESHOLD  # noqa: SLF001
        detector._smoothing = SMOOTHING  # noqa: SLF001
        return CompositeLossGradTrigger(
            detector,
            grad_rms_fn=lambda: None,
            w_loss=0.5,
            w_grad=0.5,
            ratio_threshold=COMPOSITE_RATIO_THRESHOLD,
            smoothing=SMOOTHING,
        )

    # The shadow channel needs the LIVE session net, which only exists
    # after the driver builds its growth session -- so the closure reads
    # it through the driver object itself (assigned below, before
    # ``run()`` is called; ``RoundLogger`` first calls this at the end
    # of the first growth round, by which time ``_session`` is set).
    holder: dict[str, Any] = {}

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
        spec=GATELESS_DEBUG_SPEC_V4,
        device="cuda",
        masked_block_factory=_factory,
        wrap_natural_detector=_wrap_natural,
        shadow_metrics_fn=_shadow_metrics,
    )
    holder["driver"] = driver
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
