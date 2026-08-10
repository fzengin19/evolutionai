# SPEC — Faz 6: forced-growth dry run (recovery-plan task 4/5, growth-fires half)

## 0. Context

Task 3/5 (no-growth control run, SPEC_faz6_no_growth_control_run.md,
merged as commit `075d453`) proved the real `KosuADriver` path runs a
real training loop and holds at zero commits when growth is
structurally disabled. That was personally re-run on GPU by Claude
against the newly-regenerated real corpus
(`data/data.bin`/`data/dev.bin`, ~19.98B/20M tokens, manifest
re-pinned) and completed cleanly: `status="total_ceiling"`,
`commits=0`.

This SPEC is the MIRROR case, the other half of Phase 6's
"comprehensive QA and dry run" requirement
(`docs/plans/2026-08-04-ilk-buyuyen-model-kosusu-kurtarma-plani.md`
Phase 6): a small-but-real GPU dry run where growth IS forced to fire,
proving the mechanical dock path itself works end to end (Lego docks,
architecture grows, checkpoint/event-log machinery records it, the
existing `_assert_frozen_base` post-commit check — already wired into
the driver at `run_kosu_a.py:2944`, called automatically after every
commit — passes on a REAL docked block). This is a MECHANICAL proof,
not a scientific one: it does not claim the natural saturation
detector's judgement is correct, only that the docking machinery
itself is wired correctly and survives a real commit on GPU with real
data.

Code-only SPEC, same split as task 3/5: Claude executes the real GPU
run personally afterward (Tier 2, via `~/.evoenv`) and folds the
result into the run-readiness report (task 5/5).

## 1. Add the forced-growth script (experiment code)

**New file:**
`experiments/growth_tournament/2026-07-30-live-tournament/code/run_kosu_a_forced_growth.py`

Mirrors `run_kosu_a_control.py`'s shape (same file already merged and
GPU-verified — read it first for the established pattern:
`CONTROL_SPEC` via `dataclasses.replace(RUN_A_SPEC, ...)`, a
`KosuADriver` subclass overriding `_build_growth_session` to swap the
detector and re-point `self._trigger`/`self._round_logger`/
`gc._detector` together, a thin `_parse_args`/`main` CLI).

**Critical difference from the no-growth script — a trigger shim is
required, not a bare detector swap:** the no-growth path NEVER calls
`self._current_trigger()` / `self._gating_trigger_snapshot()`
(`run_kosu_a.py:3163`, `:3148`) because those are only invoked by the
LIVE tournament recipe when an event is actually being built, which
never happens when growth never fires. A FORCED growth event DOES
reach that code path, and both methods unconditionally read
`trigger.natural.latest` and `trigger.last_trigger` off
`self._trigger` — assuming the real production trigger's shape
(`GateAwareNaturalTrigger`/`NaturalOrBackstopTrigger`, both of which
expose `.natural` and `.last_trigger`). `StepBudgetSaturationDetector`
exposes NEITHER attribute (it is a bare two-method class), so
swapping it in directly as `self._trigger` makes
`_gating_trigger_snapshot()`'s `trigger.natural.latest` raise
`AttributeError` the moment the forced event's record is built —
this is a NEW crash risk, not merely a telemetry-completeness
question (`RoundLogger.should_grow`'s own `except AttributeError`
guard around `last_trigger` does NOT help here: `_current_trigger()`
and `_gating_trigger_snapshot()` are `KosuADriver` methods, not
`RoundLogger` methods, and neither has a matching guard).
`StepBudgetSaturationDetector(every_n_steps=1)` already exists in
production and is already used for an "always fire" purpose
(`run_kosu_a.py`'s resume-replay path, ~line 4121) — but that usage
is safe ONLY because replay uses `_replay_live_recipe`, which never
calls `_current_trigger()`/`_gating_trigger_snapshot()` at all. This
SPEC's live (non-replay) forced event has no such exemption.

**Fix:** wrap `StepBudgetSaturationDetector` in a small shim, defined
in THIS script (not in `evolutionai/`, since it exists only to satisfy
this driver-integration seam, not as a general reusable policy),
that supplies the `.natural` / `.last_trigger` / `.elapsed()` surface
the driver's trigger-reading code expects:

```python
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
```

Adjust field names/values only if they don't match the live
`_KosuASpec`/`KosuADriver` (read `run_kosu_a.py` and the merged
`run_kosu_a_control.py` first, they are the ground truth); do not
invent new spec fields.

## 2. CPU-fast test proving a forced commit actually lands

**File:**
`experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py`
(same directory; the autouse `_tiny_data_dir` fixture applies
automatically, same as `test_no_growth_control_driver_never_commits`).

```python
def test_forced_growth_driver_commits_and_grows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R-FORCED-GROWTH -- StepBudgetSaturationDetector(every_n_steps=1),
    wrapped in the driver-shaped ``_ForcedTrigger`` shim, forces a
    real commit; the architecture actually grows, the driver's own
    post-commit frozen-base assertion (already wired at every commit)
    is actually INVOKED and does not raise, and the event log records
    the forced mechanism honestly.

    Must fail when:
      1. ``_build_growth_session`` is NOT overridden (the natural
         detector never fires within a handful of TINY_SPEC rounds,
         ``commits`` stays 0);
      2. the override swaps only ``gc._detector`` and leaves
         ``self._trigger``/``self._round_logger`` stale -- caught by
         the identity assertions (mirroring the no-growth test);
      3. ``strict_io=True`` on a wrapper around a bare
         ``StepBudgetSaturationDetector`` (no ``_ForcedTrigger`` shim)
         -- the first ``should_grow`` call would raise;
      4. the ``_ForcedTrigger`` shim is dropped and
         ``StepBudgetSaturationDetector`` is wired in bare -- the
         event-record build crashes with ``AttributeError`` on
         ``trigger.natural.latest`` inside
         ``_gating_trigger_snapshot()`` (this is the CRITICAL defect
         this SPEC's design section documents; the test's mere
         successful completion of `.run()` without raising already
         catches a regression back to the bare-detector design, in
         addition to the explicit assertions below);
      5. regression rollback silently discards the forced commit on
         noisy TINY-CPU data (if the permissive
         ``regression_margin``/``val_regression_eps`` override is
         dropped from ``FORCED_GROWTH_SPEC``) -- caught by
         ``commits >= 1``/``rollbacks == 0``;
      6. the frozen-base assertion becomes a silent no-op -- caught by
         the explicit call-count spy below, not merely by the absence
         of a raised exception.
    """
    from run_kosu_a_forced_growth import ForcedGrowthKosuADriver

    call_count = {"n": 0}
    real_assert = ForcedGrowthKosuADriver._assert_frozen_base

    def _spy_assert_frozen_base(self, net):
        call_count["n"] += 1
        return real_assert(self, net)

    monkeypatch.setattr(
        ForcedGrowthKosuADriver, "_assert_frozen_base", _spy_assert_frozen_base,
    )

    spec = dataclasses.replace(
        TINY_SPEC,
        growth_events=1,
        max_rounds_cap=6,
        total_ceiling_seconds=120.0,
        # Mirrors the R7 GPU-smoke mutation-target pattern (this file,
        # ~line 722-727): permissive thresholds so a genuinely-wired
        # commit is not discarded as a false "regression" on
        # near-random TINY-CPU data. This SPEC is proving the DOCKING
        # MACHINERY works, not that the regression gate's judgement is
        # correct on noise.
        regression_rollback_enabled=True,
        regression_margin=1e9,
        val_regression_eps=100.0,
    )
    driver = ForcedGrowthKosuADriver(
        run_dir=tmp_path,
        spec=spec,
        device="cpu",
        base_runner=lambda: None,
        restore_base=lambda _session: None,
    )
    record = driver.run()

    assert record["status"] == "complete"
    assert record["commits"] == 1
    assert record["rollbacks"] == 0
    assert record["docked_legos"] == 1
    assert call_count["n"] >= 1

    active_detector = driver._session.growth_controller._detector
    assert driver._trigger is active_detector
    assert driver._round_logger is active_detector

    # The architecture actually grew: block count strictly increased
    # relative to the pre-growth base. ``base_runner=lambda: None``
    # means the base phase never ran, so ``driver.base_spec`` (resolved
    # inside ``_run_impl`` before the growth session is built) is the
    # only reliable pre-growth block-count baseline.
    assert len(driver._session.net.blocks) > int(driver.base_spec.n_layers)

    # The event log honestly records a FORCED, not a natural, trigger.
    # ``record["trigger"]`` is set from ``self._trigger_provider()``
    # (== ``_current_trigger()``) at write time (run_kosu_a.py:1024);
    # ``_current_trigger()`` returns ``trigger.last_trigger`` when set,
    # which ``_ForcedTrigger.last_trigger`` pins to ``"backstop"``.
    # ``record["outcome"]`` is written AFTER the commit/rollback
    # decision, by a later in-place rewrite of the trailing log entry
    # (run_kosu_a.py:2877), not by ``next()`` itself.
    events = _read_event_log(tmp_path, spec)
    assert len(events) == 1
    assert events[0]["outcome"] == "committed"
    assert events[0]["trigger"] == "backstop"
```

If `_read_event_log` is not the correct existing helper name/signature
for reading `event_log.jsonl` in this test file, grep the existing
tests in this same file for how they already assert on event-log
content (several already do, e.g. around the resume/replay tests) and
match that exact pattern instead of guessing a new one.

## TEST PLAN

### (a) Per-acceptance-criterion behavioral test sketches

| # | Acceptance criterion | Test sketch |
|---|---|---|
| 1 | `ForcedGrowthKosuADriver` forces a real commit on the real training loop (§1) | `test_forced_growth_driver_commits_and_grows`: build on `TINY_SPEC` with permissive regression thresholds, no-op `base_runner`/`restore_base`, run → `record["status"] == "complete"`, `record["commits"] == 1`, `record["rollbacks"] == 0`. |
| 2 | `gc._detector`/`self._trigger`/`self._round_logger` stay consistent after the override (§1) | Same test: identity assertions. |
| 3 | The architecture actually grows (§1) | Same test: `len(driver._session.net.blocks) > int(driver.base_spec.n_layers)`. |
| 4 | The driver's own `_assert_frozen_base` post-commit check is actually invoked and does not raise (§0) | Same test: a `monkeypatch`-installed call-count spy around `_assert_frozen_base` asserts `call_count["n"] >= 1`, not just indirect non-crash. |
| 5 | Commit count and docked-Lego count agree (no counter drift) | Same test: `record["commits"] == record["docked_legos"] == 1`. |
| 6 | The event log honestly tags the trigger as forced (backstop), not natural | Same test: `events[0]["outcome"] == "committed"`, `events[0]["trigger"] == "backstop"`. |
| 7 | The `_ForcedTrigger` shim prevents the `AttributeError` crash a bare `StepBudgetSaturationDetector` swap would cause (§1 design note) | Same test, implicitly: `.run()` completing at all (reaching any assertion) already proves the shim works; sketch/mutation #4 below names this explicitly as a required-to-catch regression. |

### (b) Named mutations / failure modes the suite is required to catch

1. **`_build_growth_session` not overridden** — commits stay 0, caught by sketch #1.
2. **Override swaps only `gc._detector`, leaves `self._trigger`/`self._round_logger` stale** — caught by sketch #2's identity assertions.
3. **`strict_io=True`** with the bare inner detector (no shim) — first `should_grow` raises `RuntimeError`, test fails before assertions.
4. **`_ForcedTrigger` shim dropped, bare `StepBudgetSaturationDetector` wired in directly** — `_gating_trigger_snapshot()` raises `AttributeError` on `trigger.natural.latest` when the forced event's record is built; `.run()` never returns, test fails with that exception. This is the CRITICAL defect this SPEC's design section exists to prevent.
5. **Permissive regression override (`regression_margin=1e9, val_regression_eps=100.0`) dropped** — the forced commit is plausibly rolled back on noisy TINY-CPU data; caught by `record["rollbacks"] == 0` / `record["commits"] == 1` failing.
6. **`_assert_frozen_base` becomes a silent no-op** (e.g. an early `return` added, or the call site at `run_kosu_a.py:2944` removed) — caught by the explicit call-count spy (`call_count["n"] >= 1`), not merely by the test's completion.
7. **Event log mislabels the trigger** (e.g. hardcodes `"natural"` regardless of what actually fired) — caught by `events[0]["trigger"] == "backstop"`.

### (c) Explicitly OUT of audit scope

- Executing `run_kosu_a_forced_growth.py` against a real GPU with the real corpus — Claude performs this manually post-merge (Tier 2-plus), reported in the run-readiness report (task 5/5).
- Whether the FORCED commit's winning Lego is a "good" one by any quality metric — `StepBudgetSaturationDetector` fires unconditionally; this SPEC proves the pipe is not clogged, not that the tournament picked a good candidate.
- Re-validating Finding F / the frozen-base fix's own internal correctness in detail — already covered by `tests/growth/test_trainable_window.py`; this SPEC's spy only proves the check is INVOKED on a real forced-commit path, not that its internal logic is right (that is a different, already-closed question).
- Any change to `run_kosu_a.py`, `RUN_A_SPEC`, `TINY_SPEC`, `run_kosu_a_control.py`, or `evolutionai/growth/saturation_detector.py` — this SPEC only ADDS a new sibling script/test; `StepBudgetSaturationDetector` already exists and is unmodified.

**Tier 1:** none — this SPEC adds no new torch-free code (`StepBudgetSaturationDetector` already exists and is already tested; `_ForcedTrigger` lives in a torch-importing experiment script).

**Tier 2 (torch/GPU, Claude runs manually via `~/.evoenv` post-merge)
— exact command:**
```
python -m pytest \
  experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a.py::test_forced_growth_driver_commits_and_grows \
  -v -m "not gpu"
```
Must PASS.

## Out of scope

- The real GPU dry run execution itself (Claude does this personally after merge).
- Any change to production `evolutionai/` code — `StepBudgetSaturationDetector` already exists; nothing new is added there.
- Re-validating Finding F / the frozen-base fix in detail — already covered by `tests/growth/test_trainable_window.py`.
