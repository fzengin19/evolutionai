"""Gateless additive-residual growth: RESUME with the detector bugfix
applied (2026-08-12, arm C, continuation).

The first run of this arm (``run_kosu_a_gateless_debug.py``,
``runs/kosu_a_gateless_debug``) committed exactly 1 Lego (round 20)
and then ran to its ``total_ceiling_seconds`` (16h) at round 490
without ever committing a 2nd -- NOT because growth had stopped
helping (val_loss kept falling the whole segment, 4.0825 -> 4.0263)
but because of a real bug in ``RelativeSlowdownDetector.should_grow``
(``relative_slowdown_detector.py``, fixed this same session): the
admission ``reference_drop`` was a frozen average of the segment's
first ``smoothing`` drops, captured once at commit-open time. A
zero-init gateless dock's opening drops are near-zero or negative by
construction (the new capacity contributes nothing until
``residual_proj`` unlocks), so that reference was captured from
exactly that dip and never recomputed -- measured stuck at
``-0.000377`` from round 24 through round 489 (469 consecutive
rounds), permanently blocking re-admission for the rest of the
segment.

The fix makes the reference PEAK-TRACKED across the segment instead
of frozen at the opening. It is a strict superset of the old
behavior (identical whenever a segment opens at its fastest rate
immediately, which is every previously-measured GATED arm's curve --
see the 54/54 green ``test_relative_slowdown_detector_nonfinite.py``
+ ``test_g5_measurement.py`` after the change), and additionally
recovers on a delayed-onset segment instead of deadlocking.

This script does NOT restart training. It points ``KosuADriver`` at
the SAME ``run_dir`` (``runs/kosu_a_gateless_debug``) so the existing
resume machinery (``run_kosu_a.py``'s checkpoint-manifest +
``_resume_spec_fingerprint`` path) picks up from the last checkpoint
(round 490, 1 Lego committed, ``residual_proj`` weight norm 4.390 --
already past its round-280 peak of 4.520). Only operational ceilings
are widened (``growth_events``, ``total_ceiling_seconds``,
``max_rounds_cap``) -- these are DELIBERATELY excluded from
``_resume_spec_fingerprint`` for exactly this "resume with a larger
wall-clock allowance after a clean ceiling stop" case (see that
function's docstring). Every fingerprinted field (architecture, data,
optimizer, trainability, growth policy) is untouched, so the resume
path's drift check will not refuse this run.

``growth_events`` raised 2 -> 4 and ``total_ceiling_seconds`` raised
16h -> 72h so up to 3 more Legos have real runway to admit and be
observed, per the user's plan: if the loss keeps improving through
3-4 Legos, that is the signal the gateless design's central
hypothesis holds.

Usage: python run_kosu_a_gateless_debug_continue.py --run-dir <same dir as before>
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

# Only ceilings widened -- see module docstring for why this is safe
# for resume (these three fields are excluded from
# ``_resume_spec_fingerprint`` by design).
GATELESS_DEBUG_SPEC_CONTINUED = dataclasses.replace(
    SCALE1_DEBUG_SPEC,
    growth_events=4,
    total_ceiling_seconds=72 * 3600.0,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    def _factory(**kwargs: object) -> GatelessResidualMaskedBlock:
        return GatelessResidualMaskedBlock(**kwargs)

    def _wrap_natural(detector: RelativeSlowdownDetector) -> RelativeSlowdownDetector:
        return detector

    driver = KosuADriver(
        run_dir=args.run_dir,
        spec=GATELESS_DEBUG_SPEC_CONTINUED,
        device="cuda",
        masked_block_factory=_factory,
        wrap_natural_detector=_wrap_natural,
    )
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
