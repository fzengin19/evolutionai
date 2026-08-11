# SPEC: Faz 6 scale_1 gate-debug run (real trigger, real regression gate, faster iteration)

## 0. Purpose

Kosu A's production run (`RUN_A_SPEC`, scale_4) committed its first Lego
naturally, then its gate sat unopened for ~225 rounds / ~11,250 steps
(`runs/kosu_a_prod/round_log.jsonl`, `round_index_global` reaching 318
with `round_index_in_segment=225` at the point the run was stopped, and
`gate_open_streak` never leaving 0 across that span) with no visibility
into WHY -- fixed by `SPEC_faz6_gate_diagnostic_telemetry.md` (already
merged: `round_log.jsonl` now carries `gate_diagnostics` -- raw/effective
value, optimizer step count, m/v/x/z norms -- every round). This SPEC
reproduces the same scenario at `scale_1` (~8.9M params, per the
project's validated scale table) for MUCH faster wall-clock iteration,
so the new telemetry can actually be read against a live, evolving gate
instead of a single stale post-commit snapshot.

**This is NOT a forced or permissive dry run.** Unlike the two prior
Faz 6 scripts in this experiment folder
(`run_kosu_a_control.py`'s `NeverGrowSaturationDetector` override,
`run_kosu_a_forced_growth.py`'s `StepBudgetSaturationDetector` shim),
this run uses the REAL, UNMODIFIED `GateAwareNaturalTrigger` for growth
ADMISSION and RUN_A_SPEC's own REAL production values for the
INDEPENDENT post-integration ROLLBACK gate (`regression_margin=0.002,
val_regression_eps=1.0` -- these two are separately-wired mechanisms in
`growth_controller.py`, not one system: `GateAwareNaturalTrigger`
decides whether a growth round is even ADMITTED to fire;
`regression_margin`/`val_regression_eps` decide, AFTER a fired round
integrates a Lego, whether that specific dock gets ROLLED BACK for
hurting val loss. Neither is overridden here). The goal is to observe
the ACTUAL behavior that produced the stuck gate, not to prove the
mechanism works under favorable conditions. Because nothing about
either path is overridden, **no `KosuADriver` subclass is needed** --
this is the simplest of the three Faz 6 debug scripts: a spec + a bare
`KosuADriver(...).run()` call.

**Known limitation, not a blocker:** like production Kosu A itself,
the base phase is not resumable mid-flight -- a kill before the first
commit restarts the base phase from scratch on the next launch. This is
an existing constraint of the whole system (not introduced by this
SPEC) and is acceptable for a background debug run; it is called out
here only so a restart's cost is understood in advance.

## 1. Design

New file:
`experiments/growth_tournament/2026-07-30-live-tournament/code/run_kosu_a_scale1_debug.py`,
mirroring `run_kosu_a_control.py`'s existing module shape (docstring,
one `dataclasses.replace(RUN_A_SPEC, ...)` spec constant, a `main()`
that runs the driver and prints/checks the JSON result) -- reuse that
file's argparse/print/exit-code pattern verbatim rather than inventing
a new CLI shape.

```python
SCALE1_DEBUG_SPEC = dataclasses.replace(
    RUN_A_SPEC,
    base_scale=1.0,
    base_n_legos=1,
    base_inner_layers=8,
    base_device="cuda",
    base_autofit=True,
    # base_tokens_target, base_phase_ceiling_seconds, base_micro_batch:
    # NOT overridden -- inherit RUN_A_SPEC's own values (150M tokens,
    # 4h ceiling, micro_batch=64) unchanged. scale_1 trains faster per
    # step than scale_4, so this budget is expected to complete sooner
    # than it did in production; there is no verified per-scale
    # throughput number to justify shrinking it, and the ceiling is
    # already a handled, graceful stop path (see run_kosu_a.py's base
    # phase, which stops cleanly on ceiling with a `stopped_by_*` flag
    # in telemetry.jsonl either way).
    #
    # growth_events=2, NOT 1. The round loop's stop_flag
    # (run_kosu_a.py:3592-3596) is `... or event_log_size() >=
    # growth_events or ...`, checked at the TOP of
    # growth_controller.py's `while not stop_flag() and round <
    # max_rounds:` loop (growth_controller.py:393) -- so with
    # growth_events=1 the loop exits the SAME iteration the first Lego
    # commits, before a single post-commit round runs. growth_events=2
    # keeps the loop alive after the first commit: GateAwareNaturalTrigger
    # will refuse to admit the SECOND event until the first Lego's gate
    # proves terminally open (relative_slowdown_detector.py:571-617), so
    # every round between the first commit and either (a) the gate
    # opening and a second Lego committing, or (b) max_rounds_cap /
    # total_ceiling_seconds being hit, is exactly the post-commit
    # gate-diagnostic data this SPEC exists to collect. A second real
    # commit is a legitimate, valuable outcome (it would mean the gate
    # DOES eventually open at scale_1), not a failure of this run.
    growth_events=2,
    # RUN_A_SPEC's own real rollback thresholds -- NOT overridden,
    # unlike CONTROL_SPEC/FORCED_GROWTH_SPEC's permissive dry-run
    # values (regression_rollback_enabled=True, regression_margin=0.002,
    # val_regression_eps=1.0 all inherit from RUN_A_SPEC unchanged --
    # do not re-list them here with different values).
    total_ceiling_seconds=16 * 3600.0,  # background tmux run, generous
    train_steps_per_round=50,           # matches production round cadence
    max_rounds_cap=20_000,              # RUN_A_SPEC's own default
)
```

`main()`: reuse `run_kosu_a_control.py`'s file-level shape --
docstring, imports, `_parse_args()` (`--run-dir`, nothing else), and
the `driver.run()` + `print(json.dumps(record, sort_keys=True))` call
sequence, copied verbatim. Do **not** reuse that script's (or
`run_kosu_a_forced_growth.py`'s) exit-code health-check block
(`if commits < 1: ... return 1`, etc.) -- **this run may legitimately
end with `commits == 0`** (natural saturation might never fire within
the ceiling) or with one docked gate that never opens a path to a
second commit; either outcome is observational data, not a pass/fail
condition for this script. `main()` returns 0 whenever `driver.run()`
returns without raising, full stop -- no result-shape assertions.

## 2. Test plan

New file: `experiments/growth_tournament/2026-07-30-live-tournament/code/test_run_kosu_a_scale1_debug.py`
(CPU-fast, Tier 1 -- no GPU/corpus touched, same discipline as the
sibling SPECs' CPU-only test injections via
`base_runner=lambda: None, restore_base=lambda _session: None`).

| # | Acceptance criterion | Test sketch | Named mutation that must turn it red |
|---|---|---|---|
| T1 | `growth_events == 2`, not 1 | `assert SCALE1_DEBUG_SPEC.growth_events == 2` with a comment citing §1's stop_flag reasoning | Change `growth_events` back to `1` in the spec constant |
| T2 | Rollback thresholds are UNCHANGED from `RUN_A_SPEC` | `assert SCALE1_DEBUG_SPEC.regression_margin == RUN_A_SPEC.regression_margin` and same for `val_regression_eps` and `regression_rollback_enabled` | Hardcode a permissive override (e.g. `1e9`) on either field |
| T3 | Only the documented fields differ from `RUN_A_SPEC` | Compute the field-by-field diff between `SCALE1_DEBUG_SPEC` and `RUN_A_SPEC` (`dataclasses.fields` + `getattr` comparison) and assert the changed-field set equals exactly `{base_scale, base_n_legos, base_inner_layers, base_device, base_autofit, growth_events, total_ceiling_seconds, train_steps_per_round, max_rounds_cap}` | Add or remove any override without updating the expected set -- catches silent scope creep in either direction |
| T4 | `base_tokens_target`/`base_phase_ceiling_seconds`/`base_micro_batch` are inherited, not overridden | `assert SCALE1_DEBUG_SPEC.base_tokens_target == RUN_A_SPEC.base_tokens_target` (and the other two) -- redundant with T3's set check but pins the specific HIGH finding this fixes | Reintroduce a `base_tokens_target=40_000_000`-style override |
| T5 | The script never asserts a specific `commits`/`status` value | `assert "commits" not in inspect.getsource(main).lower()` is too fragile -- instead: call `main()` with the CPU-injected driver (`base_runner=lambda: None`) via a thin wrapper that swaps `KosuADriver` for a stub returning a fixed record with `commits=0`, and assert `main()` still returns `0` | Add an `if commits < 1: return 1` block copied from the sibling scripts |
| T6 | `_parse_args` accepts only `--run-dir` | `_parse_args(["--run-dir", str(tmp_path)])` succeeds; `_parse_args([])` raises `SystemExit` (argparse's required-arg behavior) | Make `--run-dir` optional or add an extra required flag |

Out of audit for this SPEC (no test required, no code touches these):
`evolutionai/model/wrappers/base.py` (`MaskWrapper.gate_raw_value`/
`gate_effective_value`, load-bearing but already exercised by
`SPEC_faz6_gate_diagnostic_telemetry.md`'s test suite),
`evolutionai/training/optimizer/sf_normuon.py` (`param_diagnostics`,
same reason), `round_logger.py`, `relative_slowdown_detector.py` --
all shared production/experiment code this SPEC reads through but does
not modify.

## 3. Explicit non-goals

- No change to `run_kosu_a.py`, `relative_slowdown_detector.py`,
  `round_logger.py`, `sf_normuon.py`, or
  `evolutionai/model/wrappers/base.py` (`MaskWrapper.gate_raw_value`/
  `gate_effective_value`) -- all shared production/experiment code this
  SPEC's new script reads through at runtime but does not modify; they
  already carry the gate diagnostics telemetry this run exists to
  exercise, landed by `SPEC_faz6_gate_diagnostic_telemetry.md`.
- No root-cause fix for the stuck gate. This SPEC only produces the
  data; the root-cause discussion happens separately (ai council,
  scheduled after this run has produced real `round_log.jsonl` rows to
  reason about), and any resulting fix gets its OWN SPEC.
