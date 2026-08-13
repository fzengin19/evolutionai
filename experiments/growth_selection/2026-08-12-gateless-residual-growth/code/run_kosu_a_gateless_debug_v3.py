"""Gateless additive-residual growth: RESUME with a wider smoothing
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
from token_floor_trigger import TokenFloorGatedTrigger  # noqa: E402

# Unchanged from v2.
NEW_RATIO_THRESHOLD = 0.10
_TOKENS_PER_PARAM_FLOOR = 250
_REPRESENTATIVE_ADDED_PARAMS = 6_197_383
MIN_TOKENS_FLOOR = _TOKENS_PER_PARAM_FLOOR * _REPRESENTATIVE_ADDED_PARAMS
_TOKENS_PER_STEP = 188_416
_TRAIN_STEPS_PER_ROUND = 50
TOKENS_PER_ROUND = _TOKENS_PER_STEP * _TRAIN_STEPS_PER_ROUND

# NEW in v3: widen the smoothed-drop window 2 -> 4. Directly validated
# on the recorded v2 data (this file's module docstring); see also
# ai-team council 20260813-180043-council-549's provisional K=3/
# min_delta recommendation, which this simpler fix is a data-backed
# alternative to, not a rejection of -- both attack the same noise-
# domination failure mode, and the recomputed-offline evidence for
# THIS specific fix is direct (not extrapolated from other papers).
NEW_SMOOTHING = 4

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

    def _wrap_natural(detector: RelativeSlowdownDetector) -> TokenFloorGatedTrigger:
        detector._ratio_threshold = NEW_RATIO_THRESHOLD  # noqa: SLF001
        detector._smoothing = NEW_SMOOTHING  # noqa: SLF001
        return TokenFloorGatedTrigger(
            detector,
            tokens_per_round=TOKENS_PER_ROUND,
            min_tokens_floor=MIN_TOKENS_FLOOR,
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
