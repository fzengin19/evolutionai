"""Forced-growth dry run (Faz 6 recovery-plan task 4/5, growth-fires half).

Drives the REAL KosuADriver end-to-end training loop (real base
build, real corpus reads, real optimizer steps) with the growth
trigger forced to fire on the first opportunity via
``StepBudgetSaturationDetector(every_n_steps=1)``, wrapped in a
driver-shaped shim so the driver's own trigger-telemetry readers
(``_current_trigger`` / ``_gating_trigger_snapshot``) do not crash.
Proves the MECHANICAL dock path end to end:
  - a real growth event is admitted and committed,
  - the architecture actually grows (block count increases),
  - the driver's own post-commit ``_assert_frozen_base`` check
    (already wired at every commit, run_kosu_a.py:2944) passes
    against a REAL docked block, not a synthetic one,
  - the run continues afterward without crashing.

This does NOT validate the natural saturation detector's judgement
(that is what the untouched production `RUN_A_SPEC` path does in the
real Kosu A run) -- it only proves the docking MACHINERY is wired
correctly. Small-but-real (scale_1, ~8.9M params) for a fast GPU
dry run, matching ``run_kosu_a_control.py``'s sizing rationale.

Also disables the regression-rollback gate for this dry run
(``regression_margin=1e9, val_regression_eps=100.0``, mirroring the
existing R7 GPU-smoke test's mutation-target pattern in
``test_run_kosu_a.py``): on a fresh, barely-trained scale_1 base the
post-integration val loss is close to noise, and a strict production
threshold could reject the forced dock as a "regression" for reasons
that have nothing to do with whether the DOCKING MACHINERY itself
works, which is the only thing this dry run is trying to prove.

Usage: python run_kosu_a_forced_growth.py --run-dir <dir>
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

from evolutionai.growth.saturation_detector import StepBudgetSaturationDetector
from round_logger import RoundLogger
from run_kosu_a import RUN_A_SPEC, KosuADriver, LegoSpec

# Small-but-real forced-growth spec: same scale_1 sizing as
# run_kosu_a_control.py's CONTROL_SPEC, but ``growth_events=1`` (only
# need to prove ONE dock happens), permissive regression thresholds
# (see module docstring), and a slightly longer
# ``total_ceiling_seconds`` than the no-growth control's 15 minutes --
# a real commit does real post-commit work (optimizer/param-group
# surgery, a resumable checkpoint save) that the no-growth path never
# exercises, so the ceiling gives that extra step room to complete
# rather than racing a tight clock. ``growth_interval_seconds`` is
# irrelevant here (same as in CONTROL_SPEC): it only feeds the
# isolated CPU/TINY backstop-trigger construction branch
# (``base_scale is None``), which this scale_1 spec never takes
# (`run_kosu_a.py`'s `if self.spec.base_scale is None: ... else:
# GateAwareNaturalTrigger(...)`); left at its RUN_A_SPEC default
# rather than overridden to avoid implying it does something here.
FORCED_GROWTH_SPEC = dataclasses.replace(
    RUN_A_SPEC,
    base_scale=1.0,
    base_n_legos=1,
    base_inner_layers=8,
    base_device="cuda",
    base_autofit=True,
    base_tokens_target=2_000_000,
    base_phase_ceiling_seconds=10 * 60.0,
    base_micro_batch=32,
    growth_events=1,
    regression_rollback_enabled=True,
    regression_margin=1e9,
    val_regression_eps=100.0,
    total_ceiling_seconds=20 * 60.0,
    train_steps_per_round=50,
    max_rounds_cap=50,
)


class _ForcedTrigger:
    """Driver-shaped shim around ``StepBudgetSaturationDetector``.

    ``KosuADriver._current_trigger()`` and ``_gating_trigger_snapshot()``
    (run_kosu_a.py:3163, :3148) unconditionally read ``self._trigger
    .natural.latest`` and ``self._trigger.last_trigger``, assuming the
    real production trigger's shape
    (``GateAwareNaturalTrigger``/``NaturalOrBackstopTrigger``, both of
    which expose ``.natural`` -- an inner ``RelativeSlowdownDetector``
    -- and ``.last_trigger``). ``StepBudgetSaturationDetector`` is a
    bare two-method class with neither attribute; swapping it in as
    ``self._trigger`` directly would raise ``AttributeError`` the
    moment a forced event's record is built (this is NOT hit by the
    no-growth control run, which never reaches an event at all, and
    NOT hit by the existing resume-replay use of the same detector
    class, which uses a different recipe that never calls these two
    methods). This shim exists ONLY to satisfy that seam; it carries
    no telemetry of its own beyond a static "forced" tag, which is
    the honest value here (there is no real natural-trigger signal to
    report when the decision is forced rather than earned).
    """

    def __init__(self, inner: StepBudgetSaturationDetector) -> None:
        self._inner = inner
        self.last_trigger = "backstop"

    class _NaturalStub:
        latest = {
            "fired": True,
            "reason": "forced by StepBudgetSaturationDetector (Faz 6 dry run)",
        }

    natural = _NaturalStub()

    def should_grow(self, *, history: list[float]) -> bool:
        return self._inner.should_grow(history=history)

    def note_growth_event(self, history_length: int) -> None:
        """No-op: ``StepBudgetSaturationDetector`` has no internal state to
        reset (its ``should_grow`` is a pure function of the history length).

        The wrapper ``RoundLogger`` forwards every
        ``note_growth_event`` to the wrapped detector; the post-commit
        hook at ``run_kosu_a.py:2756`` therefore reaches this method when
        a forced event is committed. The SPEC's design note lists only
        ``.natural`` / ``.last_trigger`` / ``.elapsed()`` as the surface
        the driver's trigger-reading code expects, but the post-commit
        ``note_growth_event`` is a SEPARATE call site on the same wrapper
        whose omission would raise ``AttributeError`` on the first commit.
        Leaving the method a no-op preserves the SPEC's intent (the
        forced firing decision is unchanged) and is the minimum faithful
        fix needed to make the script runnable end-to-end.
        """
        return None

    def elapsed(self) -> float:
        return 0.0


class ForcedGrowthKosuADriver(KosuADriver):
    """``KosuADriver`` with the growth trigger forced to fire ASAP.

    See ``run_kosu_a_control.py``'s ``NoGrowthKosuADriver`` for the
    full rationale of WHY ``gc._detector``, ``self._trigger``, and
    ``self._round_logger`` must all be re-pointed to the SAME wrapper
    object together (that class's docstring covers the desync risk
    in detail; the same reasoning applies here unchanged). See
    ``_ForcedTrigger`` above for why the wrapped object cannot be a
    bare ``StepBudgetSaturationDetector`` here, unlike a context that
    never reaches the live trigger-telemetry readers.

    ``strict_io=False`` for the same telemetry-availability reason as
    ``NoGrowthKosuADriver``: ``RoundLogger.should_grow`` additionally
    reads ``wrapped.natural.latest`` for its OWN per-round JSONL row
    (a separate concern from the driver's ``_gating_trigger_snapshot``
    above) -- ``_ForcedTrigger.natural.latest`` supplies a real static
    dict so this actually succeeds even under ``strict_io=True``, but
    ``False`` is kept for consistency with the no-growth script and
    because the round-log row's numeric fields (``reference_drop``,
    ``current_drop``, etc.) are still honestly absent for a forced
    decision.
    """

    def _build_growth_session(self, *, replay_specs: list[LegoSpec] | None) -> Any:
        session = super()._build_growth_session(replay_specs=replay_specs)
        forced = _ForcedTrigger(StepBudgetSaturationDetector(every_n_steps=1))
        round_logger = RoundLogger(
            forced,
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
    driver = ForcedGrowthKosuADriver(
        run_dir=args.run_dir, spec=FORCED_GROWTH_SPEC, device="cuda",
    )
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    commits = int(record.get("commits", -1))
    if commits < 1:
        print(
            f"[run_kosu_a_forced_growth] FAIL: expected >=1 commit, got "
            f"{commits} -- the forced detector did not produce a dock",
        )
        return 1
    if int(record.get("docked_legos", -1)) != commits:
        print(
            f"[run_kosu_a_forced_growth] FAIL: commits={commits} but "
            f"docked_legos={record.get('docked_legos')} -- counter drift",
        )
        return 1
    return 0 if record.get("status") in (
        "complete", "hold", "stopped", "base_ceiling", "event_ceiling",
        "total_ceiling", "round_ceiling",
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
