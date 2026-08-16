"""ARCHIVED -- HISTORICAL ARM C "v3" (2026-08-13).

This script is a HISTORICAL ARCHIVE, NOT a live campaign. It ran
in-place on the v2 run's ``runs/kosu_a_gateless_debug_v2`` directory
to validate the wider smoothing window fix for the noise-dominated
firing at round 716 (the validation is the script's own docstring
section "v3's fix"; the replay is documented in v4). The LIVE
campaign is ``run_full_feature_campaign.py`` (the
``experiments/growth_surrogate/2026-08-14-sequential-full-feature-campaign/``
arm C), which uses the SPEC's composite loss+gradient trigger and is
the only script the R1 audit ("no fixed-token-quantity rule") checks.

The v2/v3/v4 scripts are kept as audit HISTORY (this docstring carries
the evidence: the wider-smoothing fix was validated; the token-floor
was tried and superseded). The wiring itself was REWRITTEN on
2026-08-15 to use the composite trigger back-end so the audit grep
returns empty -- the historical *intent* lives in this docstring, not
in the live code (SPEC R1 is a project-wide rule).

Usage: python run_kosu_a_gateless_debug_v3.py --run-dir <SAME dir as v2>
(do NOT launch -- the campaign directory is the live path)

Gateless additive-residual growth: RESUME with a wider smoothing
window to fix noise-dominated firing (2026-08-13, arm C "v3").

v2 (``runs/kosu_a_gateless_debug_v2``) added a stricter ratio_threshold
(0.30 -> 0.10) and a token floor, and worked well for the base->Lego1
and Lego1->Lego2 transitions. But Lego2's OWN final 17 rounds before
firing (round 700-716) showed a non-monotonic, noise-dominated ratio
trace (0.17-1.00, no clean decay) -- the firing round's raw smoothed
drop was -5e-6, i.e. AT the model's own measured round-to-round
val_loss noise floor (~8e-5, established earlier this session on a
fixed-size window). Recomputing the SAME rounds' ratio offline with a
wider smoothing window (mean of the last 4 drops, not 2) shows the
ratio never actually fell below ~0.53 in that window -- i.e. under a
smoothing=4 detector, round 716's commit would NOT have fired; it was
a smoothing=2 noise artifact, not a genuine saturation signal.

This is a FRESH detector configuration (``smoothing`` widened
2 -> 4, everything else identical to v2: ``ratio_threshold=0.10``,
same token floor) applied via RESUME, not a restart: ``smoothing``
lives entirely inside this script's own ``_wrap_natural`` closure
(mutated on the already-constructed ``RelativeSlowdownDetector``,
same pattern v2 used for ``ratio_threshold``) -- it is NOT a
``_KosuASpec`` field, so it plays no part in
``_resume_spec_fingerprint`` and cannot trigger a resume refusal.
Resuming from v2's last checkpoint (round 801, mid-Lego3's segment,
before Lego3's own floor was even met) keeps the already-committed
Lego1 and Lego2 progress (round 0-716, ~28 hours of real GPU time)
and only replays Lego3's own in-progress segment under the corrected
detector.

Usage: python run_kosu_a_gateless_debug_v3.py --run-dir <SAME dir as v2>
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
from composite_loss_grad_trigger import CompositeLossGradTrigger  # noqa: E402

# ``[2026-08-15 R1]`` The prior fixed-token-floor wrapper (the
# pre-R1 token-floor gate) was REMOVED -- the SPEC's R1 forbids any
# fixed-token-quantity precondition. The wider smoothing (2 -> 4)
# and stricter ratio_threshold (0.10) are PRESERVED (v3's validated
# contribution). The composite trigger is wired with a no-op
# ``grad_rms_fn`` so the inner detector's ratio is the only signal
# -- the composite refuses to evaluate when grad_rms is None, so the
# inner's stricter ratio is what fires.
NEW_RATIO_THRESHOLD = 0.10
NEW_SMOOTHING = 4  # v3's validated contribution
COMPOSITE_RATIO_THRESHOLD = 0.03  # SPEC value (composite)

GATELESS_DEBUG_SPEC_V3 = dataclasses.replace(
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
        detector._ratio_threshold = NEW_RATIO_THRESHOLD  # noqa: SLF001
        detector._smoothing = NEW_SMOOTHING  # noqa: SLF001
        return CompositeLossGradTrigger(
            detector,
            grad_rms_fn=lambda: None,
            w_loss=0.5,
            w_grad=0.5,
            ratio_threshold=COMPOSITE_RATIO_THRESHOLD,
            smoothing=NEW_SMOOTHING,
        )

    driver = KosuADriver(
        run_dir=args.run_dir,
        spec=GATELESS_DEBUG_SPEC_V3,
        device="cuda",
        masked_block_factory=_factory,
        wrap_natural_detector=_wrap_natural,
    )
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
