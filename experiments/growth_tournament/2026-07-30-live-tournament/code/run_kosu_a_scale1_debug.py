"""Scale_1 gate-debug run (Faz 6 recovery-plan task 5/5).

Drives the REAL ``KosuADriver`` end-to-end training loop (real base
build, real corpus reads, real optimizer steps) at ``scale_1`` (~8.9M
params, per the project's validated scale table) with two specific
properties intact from RUN_A_SPEC that make this an OBSERVATIONAL
debug run, not a forced/permissive dry run:

  1. The growth ADMISSION trigger is the REAL, UNMODIFIED
     ``GateAwareNaturalTrigger`` -- exactly the mechanism that
     produced the stuck gate in the production Kosu A run. The
     ``run_kosu_a_control.py`` / ``run_kosu_a_forced_growth.py``
     overrides (``NeverGrowSaturationDetector`` /
     ``StepBudgetSaturationDetector``) are NOT applied here; the
     natural trigger decides on its own merits.
  2. The post-integration ROLLBACK gate keeps RUN_A_SPEC's own
     production thresholds (``regression_margin=0.002``,
     ``val_regression_eps=1.0``, ``regression_rollback_enabled=True``).
     ``growth_controller.py`` wires these separately from the natural
     trigger: the trigger decides whether a round is ADMITTED, the
     rollback gate decides, AFTER a fired round integrates a Lego,
     whether that dock gets rolled back for hurting val loss.
     Relaxing either one (as the sibling Faz 6 dry-run scripts do
     for their own reasons) would defeat the purpose of this run,
     which is to observe the ACTUAL behaviour that produced the
     stuck gate.

Because neither path is overridden, **no ``KosuADriver`` subclass is
needed** -- this is the simplest of the three Faz 6 debug scripts: a
spec plus a bare ``KosuADriver(...).run()`` call.

``growth_events=2`` (NOT 1) is deliberate: the round loop's
``stop_flag`` (``run_kosu_a.py:3592-3596``) is checked at the TOP of
``growth_controller.py``'s ``while not stop_flag() and round <
max_rounds:`` loop (line 393) -- so with ``growth_events=1`` the
loop exits the SAME iteration the first Lego commits, before a single
post-commit round runs. ``growth_events=2`` keeps the loop alive
after the first commit so the round log collects the post-commit
gate-diagnostic rows (``gate_diagnostics`` carrying raw/effective gate
value, optimizer step count, m/v/x/z norms -- landed by
``SPEC_faz6_gate_diagnostic_telemetry.md``) that this SPEC exists to
produce. A second real commit is a legitimate, valuable outcome
(would mean the gate DOES eventually open at scale_1), not a failure
of this run.

This run may LEGITIMATELY end with ``commits == 0`` (natural
saturation might never fire within the ceiling) or with one docked
gate that never opens a path to a second commit; either outcome is
observational data, not a pass/fail condition. ``main()`` returns 0
whenever ``driver.run()`` returns without raising, full stop.

``base_tokens_target`` / ``base_phase_ceiling_seconds`` /
``base_micro_batch`` are INHERITED from RUN_A_SPEC unchanged. scale_1
trains faster per step than scale_4 so this budget is expected to
complete sooner than it did in production; there is no verified
per-scale throughput number to justify shrinking it, and the
ceiling is already a handled, graceful stop path (see
``run_kosu_a.py``'s base phase, which stops cleanly on ceiling with
a ``stopped_by_*`` flag in ``telemetry.jsonl`` either way).

Known limitation, not a blocker: like production Kosu A itself, the
base phase is not resumable mid-flight -- a kill before the first
commit restarts the base phase from scratch on the next launch. This
is an existing constraint of the whole system (not introduced by this
SPEC) and is acceptable for a background debug run.

Intermediate checkpoints + graceful stop: the per-round opt-in
checkpoint (``debug_ckpt_round_interval=10``) lands a resumable
snapshot every 10 rounds so the stuck-gate window can be diffed
post-hoc; touch ``<run_dir>/STOP`` for a clean, checkpointed stop
(``_stop_sentinel``); ``Ctrl-C`` is now a best-effort safety net, not
the documented stop path.

Usage: python run_kosu_a_scale1_debug.py --run-dir <dir>
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from run_kosu_a import RUN_A_SPEC, KosuADriver

# scale_1 spec -- see module docstring for the rationale of every
# override. ``base_tokens_target`` / ``base_phase_ceiling_seconds`` /
# ``base_micro_batch`` are inherited from RUN_A_SPEC (150M tokens,
# 4h ceiling, micro_batch=64); do NOT re-list them here.
# ``regression_rollback_enabled`` / ``regression_margin`` /
# ``val_regression_eps`` are inherited from RUN_A_SPEC (True, 0.002,
# 1.0); do NOT re-list them here. These are the two structural
# decisions that distinguish this run from the no-growth / forced-
# growth dry-run siblings.
SCALE1_DEBUG_SPEC = dataclasses.replace(
    RUN_A_SPEC,
    base_scale=1.0,
    base_n_legos=1,
    base_inner_layers=8,
    base_device="cuda",
    base_autofit=True,
    growth_events=2,
    total_ceiling_seconds=16 * 3600.0,
    train_steps_per_round=50,
    max_rounds_cap=20_000,
    # Per-round intermediate checkpoints (Faz 6 SPEC §3.1). Default
    # on RUN_A_SPEC is 0 (disabled). 10 here is sized so the
    # stuck-gate window of ~200 rounds produces ~20 checkpoints
    # (~3-4 GB) -- enough to diff against, not enough to fill the
    # disk. The first growth event still gets its own
    # ``growth_boundary`` checkpoint via the existing
    # ``_save_run_state_after_commit`` path; this opt-in only adds
    # in-between snapshots.
    debug_ckpt_round_interval=10,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    driver = KosuADriver(run_dir=args.run_dir, spec=SCALE1_DEBUG_SPEC, device="cuda")
    record = driver.run()
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
