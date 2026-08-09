"""No-growth control run (Faz 6 recovery-plan task 3/5).

Drives the REAL KosuADriver end-to-end training loop (real base
build, real corpus reads, real optimizer steps) with the growth
trigger swapped for ``NeverGrowSaturationDetector`` so growth is
STRUCTURALLY impossible. Proves the driver:
  - runs the real training loop without crashing,
  - respects its wall-clock/round ceilings,
  - exits with a clean stop status,
  - commits ZERO growth events.

This is deliberately a SMALL-but-REAL run (scale_1, ~8.9M params,
the validated anchor) -- fast enough to run in a few minutes on a
single consumer GPU while still exercising the real data/training
path, not a synthetic stand-in. It is NOT the production Kosu A
config (that stays RUN_A_SPEC, untouched).

Usage: python run_kosu_a_control.py --run-dir <dir>
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

from evolutionai.growth.saturation_detector import NeverGrowSaturationDetector
from round_logger import RoundLogger
from run_kosu_a import RUN_A_SPEC, KosuADriver, LegoSpec

# Small-but-real control spec: scale_1 (~8.9M params, validated anchor,
# see scale_profile.py) instead of production's scale_4, and short
# ceilings so the run finishes in minutes, not hours. growth_events /
# growth_interval_seconds are irrelevant here (the detector never
# fires) but kept at real values so nothing about the round loop
# itself is stubbed -- only the trigger is neutralised.
# ``base_device`` / ``base_autofit`` / ``base_inner_layers`` are carried
# over from ``RUN_A_SPEC`` (cuda / True / 8) by ``dataclasses.replace``
# -- listed EXPLICITLY below rather than left implicit, so a reader does
# not have to cross-reference ``RUN_A_SPEC`` to know this is a real GPU
# run, not a CPU/autofit-disabled seam.
CONTROL_SPEC = dataclasses.replace(
    RUN_A_SPEC,
    base_scale=1.0,
    base_n_legos=1,
    base_inner_layers=8,
    base_device="cuda",
    base_autofit=True,
    base_tokens_target=2_000_000,
    base_phase_ceiling_seconds=10 * 60.0,
    base_micro_batch=32,
    total_ceiling_seconds=15 * 60.0,
    train_steps_per_round=50,
    max_rounds_cap=200,
)


class NoGrowthKosuADriver(KosuADriver):
    """``KosuADriver`` with the growth trigger neutralised.

    Overrides the one seam that builds the growth session; every
    other method (base phase, ceilings, checkpointing, event log)
    is the REAL, unmodified driver behaviour.

    The base ``_build_growth_session`` wraps its real trigger in a
    ``RoundLogger`` and stores that SAME wrapper on both
    ``session.growth_controller._detector`` AND the driver's own
    ``self._trigger`` / ``self._round_logger`` (``_current_trigger()``
    and the durable round log both read ``self._trigger``, not the
    controller's ``_detector`` directly). Swapping only the
    controller's ``_detector`` and leaving ``self._trigger`` /
    ``self._round_logger`` pointed at the ORIGINAL real-trigger
    RoundLogger would desync the two -- ``_current_trigger()`` would
    keep reporting the real trigger's (always-``None``, since it never
    fires either) state instead of reflecting that growth is
    structurally disabled, and the durable round log would still be
    wired to a detector nobody is actually consulting. This override
    rebuilds the SAME wrapping the base method uses, with
    ``NeverGrowSaturationDetector`` as the wrapped detector, and
    re-points all three attributes together so the driver is
    internally consistent end to end.

    ``strict_io=False`` (unlike production's ``strict_io=True``) is
    DELIBERATE, not a relaxation for convenience: ``RoundLogger``
    reads per-round telemetry from ``wrapped.natural.latest`` or
    ``wrapped.latest`` (see ``round_logger.py``'s ``should_grow``),
    both of which only the REAL ``GateAwareNaturalTrigger`` /
    ``RelativeSlowdownDetector`` expose.
    ``NeverGrowSaturationDetector`` exposes neither (by design -- it
    is a trivial two-line policy, not a telemetry source), so with
    ``strict_io=True`` the very first round would raise
    ``RuntimeError: RoundLogger: wrapped detector exposes no
    telemetry source``. With ``strict_io=False`` the row is written
    with null telemetry fields (``reason``, ``reference_drop``, etc.)
    -- which is the HONEST value: there genuinely is no natural-
    trigger signal to report when growth is structurally disabled.
    ``should_grow``/``fired`` themselves are still recorded correctly
    (always ``False`` -- delegated straight to
    ``NeverGrowSaturationDetector``, never faked).
    """

    def _build_growth_session(self, *, replay_specs: list[LegoSpec] | None) -> Any:
        session = super()._build_growth_session(replay_specs=replay_specs)
        never_grow = NeverGrowSaturationDetector()
        round_logger = RoundLogger(
            never_grow,
            run_dir=self.run_dir,
            log_filename="round_log.jsonl",
            strict_io=False,
        )
        session.growth_controller._detector = round_logger
        self._trigger = round_logger
        self._round_logger = round_logger
        return session


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    driver = NoGrowthKosuADriver(run_dir=args.run_dir, spec=CONTROL_SPEC, device="cuda")
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    commits = int(record.get("commits", -1))
    if commits != 0:
        print(
            f"[run_kosu_a_control] FAIL: expected 0 commits, got {commits} "
            f"-- the never-grow detector did not hold",
        )
        return 1
    return 0 if record.get("status") in (
        "complete", "hold", "stopped", "base_ceiling", "event_ceiling",
        "total_ceiling", "round_ceiling",
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
