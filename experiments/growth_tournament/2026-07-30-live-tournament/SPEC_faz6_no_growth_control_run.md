# SPEC — Faz 6: no-growth control run (recovery plan task 3/5)

## 0. Context

`docs/plans/2026-08-04-ilk-buyuyen-model-kosusu-kurtarma-plani.md` Phase 6
("Comprehensive QA and dry run") requires, in addition to the 5-way QA already
completed (commits `b0ff1b3`, `91de54e`, both merged, two consecutive
final QA rounds returned 0 defects): a **no-growth control run** — a
short run of the real `KosuADriver` path with the growth trigger unable
to fire, proving the driver runs the real training loop, hits its
stopping ceiling, and exits cleanly WITHOUT ever committing a growth
event, before we ever attempt a run where growth is expected to fire
(that is task 4/5, separate SPEC).

This SPEC covers CODE ONLY. Claude runs the actual GPU control run
personally afterward (Tier 2, via `~/.evoenv`) and writes the result to
the run-readiness report (task 5/5) — the acceptance criteria below are
all mechanically checkable without running the real multi-minute GPU
job.

## 1. Add `NeverGrowSaturationDetector` (production code)

**File:** `evolutionai/growth/saturation_detector.py`

Add a new `SaturationDetector` implementation, in the same file as the
existing `StepBudgetSaturationDetector` (which fires unconditionally
after N steps — this is its mirror: a detector that NEVER fires). This
is a real, general-purpose, reusable policy implementation of the
`SaturationDetector` ABC (`evolutionai/core/interfaces/growth.py`), not
experiment-only logic — it belongs in `evolutionai/` per the project's
DI/composition rules (swappable policies are ABCs, vary them by
injecting a different implementation).

```python
class NeverGrowSaturationDetector(SaturationDetector):
    """Never fires, regardless of history.

    The mirror case of ``StepBudgetSaturationDetector``: useful to
    injected wherever a caller needs to run the real training loop
    with growth structurally impossible (e.g. a no-growth control
    run proving the driver holds/stops safely with zero commits).
    """

    def should_grow(self, *, history: Sequence[float]) -> bool:
        return False
```

Place it directly after `StepBudgetSaturationDetector`'s class body (before
`SlopeSaturationDetector`). Match the existing module's docstring style
(see the two existing classes for tone/format) — one short paragraph,
no more.

### 1a. Unit test

**File:** `tests/unit/growth/test_slope_saturation_detector.py` — this
is the existing torch-free unit-test file for this module (despite the
name, it already imports directly from
`evolutionai.growth.saturation_detector`; verified to exist and be
pure-Python, no torch import). Add the new test to this file rather
than creating a new one — extend the existing top-of-file import
(`from evolutionai.growth.saturation_detector import SlopeSaturationDetector`)
to also import `NeverGrowSaturationDetector`:

```python
def test_never_grow_detector_always_false():
    det = NeverGrowSaturationDetector()
    assert det.should_grow(history=[]) is False
    assert det.should_grow(history=[1.0]) is False
    assert det.should_grow(history=[5.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0]) is False
    # Flat history is exactly the pattern that WOULD fire
    # SlopeSaturationDetector -- confirm this detector still refuses.
    assert det.should_grow(history=[float("nan")] * 10) is False
```

This is Tier 1 (torch-free, pure Python) — must run in the `.venv`
pure-lane gate.

## 2. Add the no-growth control-run script (experiment code)

**New file:**
`experiments/growth_tournament/2026-07-30-live-tournament/code/run_kosu_a_control.py`

This is a STANDALONE script — it does not modify `run_kosu_a.py` at all
(no new CLI flags on the production entrypoint; `run_kosu_a.py`'s own
docstring/comment at its `_parse_args` forbids adding a broad knob
there — "No Knob Creep"). Instead it imports from `run_kosu_a` and
SUBCLASSES `KosuADriver`, per the project's DI convention (vary
behaviour by subclassing/injecting, never by editing the production
entrypoint's own control flow).

```python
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
```

Adjust the exact `CONTROL_SPEC` values only if `RUN_A_SPEC`'s field
names/types differ from what's shown above (verify against the live
`_KosuASpec` dataclass in `run_kosu_a.py` — read it first) and if
`LegoSpec` is not the correct import name for `_build_growth_session`'s
`replay_specs` type (match whatever `run_kosu_a.py` itself imports for
that parameter's annotation). Keep the constant values as close to the
ones above as the real field constraints allow; do not invent new
spec fields.

## 3. CPU-fast test proving the never-grow subclass holds

**File:**
`experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py`
(same directory as `run_kosu_a_control.py` — the directory's
`conftest.py` already provides the autouse `_tiny_data_dir` and
`_isolate_torch_rng_between_tests` fixtures, so no new fixture is
needed).

Add one test using `TINY_SPEC` (CPU, fast) that drives
`NoGrowthKosuADriver` for several rounds and asserts zero commits.
Follow the SAME `base_runner=lambda: None, restore_base=lambda
_session: None` injection idiom already used throughout this file
(e.g. lines 160-161, 504-505) — without it, the default
`base_runner` calls the real `_run_base_phase`, which invokes
`scripts.train_base.main(...)`; on this driver's CPU/TINY seam that
returns a non-zero exit code and `_run_base_phase` raises before the
growth phase (and therefore before `NoGrowthKosuADriver`'s override)
is ever reached:

```python
def test_no_growth_control_driver_never_commits(tmp_path):
    from run_kosu_a_control import NoGrowthKosuADriver

    # ``growth_events`` only needs to be > 0 for the round-ceiling stop
    # path to fire (see ``run_kosu_a.py``'s ceiling check: it compares
    # ``n_done < target_events``); growth never actually reaches it
    # here since the detector never fires, so any positive value works
    # identically. ``max_rounds_cap`` is the value that actually bounds
    # the loop -- keeping both small and named consistently (4) avoids
    # an unexplained asymmetry between a value that matters and one
    # that doesn't.
    spec = dataclasses.replace(
        TINY_SPEC, growth_events=4, max_rounds_cap=4, total_ceiling_seconds=120.0,
    )
    driver = NoGrowthKosuADriver(
        run_dir=tmp_path, spec=spec, device="cpu",
        base_runner=lambda: None,
        restore_base=lambda _session: None,
    )
    record = driver.run()
    # ``round_ceiling`` is the ONLY correct exit here: growth_events=4
    # is never reached (0 events land), max_rounds_cap=4 is exhausted
    # first, and ``_run_impl`` returns exactly ``status="round_ceiling"``
    # for that case (see ``run_kosu_a.py`` around the
    # ``target_events`` / ``n_done < target_events`` check). Any other
    # accepted status would mean the detector fired, the ceiling logic
    # took a different branch, or the test never actually drove a real
    # round -- all of which this test exists to rule out.
    assert record["status"] == "round_ceiling"
    assert record["commits"] == 0
    assert record["rollbacks"] == 0
    assert record["event_records"] == 0
    # Directly verify the re-pointing invariant from the class
    # docstring: the controller's active detector and the driver's
    # own trigger/round-logger references must be the SAME object.
    # A no-growth run never reaches the one call site
    # (``_current_trigger()``) that would otherwise expose a stale
    # ``self._trigger`` at runtime, so this assertion is the only
    # thing in the suite that catches a regression back to
    # swapping ``gc._detector`` alone without re-pointing the other
    # two attributes.
    active_detector = driver._session.growth_controller._detector
    assert driver._trigger is active_detector
    assert driver._round_logger is active_detector
```

This test is Tier 2 (imports `torch` transitively via `run_kosu_a`),
same tier as the rest of `test_run_kosu_a.py`.

## TEST PLAN

### (a) Per-acceptance-criterion behavioral test sketches

| # | Acceptance criterion | Test sketch (input → expected effect) |
|---|---|---|
| 1 | `NeverGrowSaturationDetector.should_grow` always returns `False` (§1) | `test_never_grow_detector_always_false`: call with empty history, a single value, a monotonic-decreasing sequence, and an all-`NaN` sequence (the last is the exact shape that WOULD fire `SlopeSaturationDetector`) → every call returns `False`. |
| 2 | `NoGrowthKosuADriver` drives the real training loop and stops at `round_ceiling` with zero growth activity (§2) | `test_no_growth_control_driver_never_commits`: build the driver on `TINY_SPEC` (`growth_events=4`, `max_rounds_cap=4`), no-op `base_runner`/`restore_base`, call `.run()` → `record["status"] == "round_ceiling"`, `record["commits"] == 0`, `record["rollbacks"] == 0`, `record["event_records"] == 0`. |
| 3 | `gc._detector`, `self._trigger`, `self._round_logger` are re-pointed to the SAME object after the override (§2, the H1 fix) | Same test: `driver._trigger is driver._session.growth_controller._detector` and `driver._round_logger is driver._session.growth_controller._detector`, both `True`. |
| 4 | The never-grow `RoundLogger` wrapper does not crash despite `NeverGrowSaturationDetector` exposing no `.natural`/`.latest` telemetry (§2, `strict_io=False` rationale) | Same test, implicitly: the test only reaches its assertions if `driver.run()` returns without raising across `max_rounds_cap=4` real `should_grow` calls — a `strict_io=True` regression would raise `RuntimeError` on the first round and the test would fail with that exception rather than an assertion. |

### (b) Named mutations / failure modes the suite is required to catch

1. **`should_grow` returns `True`** (e.g. `not False`, or `len(history) >= 0`) — caught by test sketch #1 (every listed history shape would then return `True`).
2. **`NoGrowthKosuADriver` swaps only `gc._detector`, leaves `self._trigger`/`self._round_logger` pointed at the original real-trigger `RoundLogger`** (the exact regression spec-critic's H1 finding named) — caught by test sketch #3's identity assertions; NOT caught by sketches #2 or #4 alone (a no-growth run never exercises `_current_trigger()`, so the status/commit assertions would still pass even with stale references — this is why #3's assertions exist as an independent check, not incidental coverage).
3. **`base_runner`/`restore_base` omitted from the test's driver construction** — caught by test sketch #2 failing with a `RuntimeError` from `_run_base_phase` (CPU/TINY base training returning non-zero) before any assertion runs.
4. **`RoundLogger` constructed with `strict_io=True` instead of `False`** — caught by test sketch #4: the first `should_grow` call raises `RuntimeError: RoundLogger: wrapped detector exposes no telemetry source`.
5. **`CONTROL_SPEC` (§2) accidentally left at `base_scale=4.0` (production scale) instead of `1.0`** — NOT caught by any automated test in this SPEC (the CPU test uses `TINY_SPEC`, never `CONTROL_SPEC`); this is explicitly listed under out-of-audit-scope below and is instead caught manually by Claude reading the merged `CONTROL_SPEC` constant before running it on GPU.

### (c) Explicitly OUT of audit scope (the test-auditor must not block on these)

- Executing `run_kosu_a_control.py` against a real GPU with real (small) corpus data — no automated test in this repo can do this (no data, no GPU, in the sandboxed worktree); it is a manual Tier-2-plus step Claude performs personally after merge, reported separately in the run-readiness report (task 5/5).
- Verifying `CONTROL_SPEC`'s exact numeric values (`base_tokens_target=2_000_000`, `total_ceiling_seconds=15*60.0`, etc.) produce a run that finishes in "a few minutes" on real hardware — this is a real-run timing claim, not something a CPU/TINY_SPEC test can measure.
- `round_log.jsonl`'s actual on-disk row CONTENT/schema (field-by-field) for the null-telemetry case — the test only asserts the run completes without raising; it does not parse `round_log.jsonl`. Row-schema correctness for the real `RoundLogger` telemetry path is already covered by that module's own existing test suite, untouched by this SPEC.
- Any interaction between `NoGrowthKosuADriver` and the resume/crash-window/replay code paths (`_resolve_resume_crash_window`, replay recipe, etc.) — this SPEC's control run is always a single fresh, uninterrupted `.run()` call; resume behavior is out of scope for a no-growth control run.

**Tier 1 (pure-lane, torch-free, automated `.venv` gate) — exact command:**
```
python -m pytest tests/unit/growth/test_slope_saturation_detector.py -v
```
This file is pure Python (no torch import) and runs in the `.venv`
pure-lane environment used by the automated gate. It must stay
torch-free — do not add a torch import to this file for this SPEC's
test.

**Tier 2 (torch/GPU, Claude runs manually via `~/.evoenv` post-merge)
— exact command:**
```
python -m pytest \
  experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py::test_no_growth_control_driver_never_commits \
  -v -m "not gpu"
```
Must PASS. This is a CPU-mode test (`device="cpu"`, `TINY_SPEC`) so it
does not require an actual CUDA device, only a torch-enabled
interpreter (hence Tier 2, not Tier 1 — the pure-lane `.venv` has no
torch installed at all).

## Out of scope

- Actually executing `run_kosu_a_control.py` against a real GPU with a
  real (small) corpus — that is a Tier-2-plus manual step Claude
  performs personally after this SPEC merges, not part of this build.
- Any change to `run_kosu_a.py`, `RUN_A_SPEC`, or `TINY_SPEC` — this
  SPEC only ADDS a new subclass/script/detector/test; the production
  driver and its default spec are untouched.
- The real-path GPU dry run with growth actually firing — that is a
  separate task (4/5) and a separate SPEC.
