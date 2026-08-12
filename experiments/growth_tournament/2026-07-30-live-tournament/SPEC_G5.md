# SPEC — G5: the short measurement run

**REVISION 3** — `spec-critic 20260803-010420-878225-569eca` returned
FAIL with four CRITICAL and four HIGH findings. Every one was checked
against the tree by the author; **all eight were correct**. Changes are
marked `[R1-n]`. The author's errors, stated plainly so they are not
repeated: the refusal taxonomy was miscounted (three, not four), the
histogram was keyed on strings that embed floats, the wrong object's
telemetry API was cited, and `allow_nan=False` was described as
null-coercing when it raises.

Companion to `RUN_SPEC.md` (the Kosu A driver, already merged) and
`PREFLIGHT_PLAN.md` (which defines G5's five questions).

Revision 3 supersedes the historical trigger wiring described below: the
canonical scale-resolved driver now uses `GateAwareNaturalTrigger`, refuses
non-positive loss drops, and has no production wall-clock growth backstop.
G5 still changes exactly two budget fields and remains a measurement harness,
but its results measure this canonical path. They must not be compared to the
old forced-growth run as if they were the same experiment. Gate-readiness
columns are telemetry, not a G5 tuning knob or admission decision.

This SPEC covers **one deliverable**: a measurement harness that runs the
EXISTING Kosu A driver at a reduced budget and produces five numbers.

---

## 0. What this is NOT

- **NOT** a new run driver. `code/run_kosu_a.py` already exists, is
  GPU-verified, and is the thing being measured. Reimplementing any part
  of it is out of scope and a defect.
- **NOT** a change to `evolutionai/`. The engine must not be touched. No
  new config fields, no CLI flags, no `break`s, no monkey-patching of
  engine symbols. Everything below is achievable through seams the
  engine already exposes. If you believe an engine change is required,
  STOP and report it instead of making it.
- **NOT** a study with a conclusion. This SPEC states no expected result
  and no verdict. The harness computes numbers; a human reads them. Any
  hardcoded interpretation, adoption decision, or pass/fail judgement
  about the measured values in the produced code is a defect.
- **NOT** a tuning pass. The harness must not change
  `DEFAULT_RATIO_THRESHOLD`, `DEFAULT_SMOOTHING`, `micro_batch`,
  learning rate, optimizer or scheduler. It observes; it does not adjust.

---

## 1. Goal

Produce, on the production GPU, evidence for the five questions
`PREFLIGHT_PLAN.md` §G5 lists:

1. **Real tokens/sec** of the base phase and of each growth segment.
2. **Does the natural trigger ever fire** in this regime — and if not,
   which of its three distinct refusal reasons applied.
3. **Round-to-round loss drop and wobble** of the growth phase, with
   enough detail to set the ratio threshold and `smoothing`.
4. **Wall-clock of one tournament event**, and whether the successive-
   halving ladder was truncated by its 30-minute budget.
5. **Whether `micro_batch=128` survives growth**, i.e. peak VRAM per
   round as depth increases.

---

## 2. Verified ground (do not re-derive; cited so the implementer does not
rebuild what exists)

| fact | evidence |
|---|---|
| `[R1-1]` The entrypoint is a CLASS, not a function: `KosuADriver(...).run()` | `code/run_kosu_a.py:1117` (class), `:2181` (`def run(self) -> dict`). There is no module-level `run(...)`. The author's §2/§4 named one; it does not exist. `main(argv)` at `:2819` is the CLI wrapper. |
| `[R1-2]` The INJECTED detector is `NaturalOrBackstopTrigger`, which has **no** `latest()` | `relative_slowdown_detector.py:312` (class), `:366` (`should_grow`). It exposes `natural` (property → the inner `RelativeSlowdownDetector`) at `:350` and `last_trigger` (property → `"natural"`/`"backstop"`/`None`) at `:355`. **Per-round telemetry must be read as `wrapped.natural.latest()`; `wrapped.latest()` would raise.** |
| `[R1-3]` `last_trigger` is the ONLY in-process source for the natural-vs-backstop split | `relative_slowdown_detector.py:355,368,371,373`. The author omitted it; without it question 2 is unanswerable from the round log. |
| The inner detector exposes per-call telemetry | `relative_slowdown_detector.py:290-312` — `_record` populates `fired`, `reason`, `reference_drop`, `current_drop`, `ratio`, `grad_cv`, `grad_live_blocks` |
| Both objects handle segment boundaries | `relative_slowdown_detector.py:362` — `NaturalOrBackstopTrigger.note_growth_event` forwards to the inner detector AND resets its own clock |
| Per-event tournament telemetry ALREADY records truncation and VRAM | `code/recorder.py:163,184,185,195` — `degraded`, `rungs_planned`, `rungs_actually_run`, `peak_vram_bytes` |
| `[R1-4]` Those rows live in **`tournament_event_NNNN.jsonl`** (zero-padded to 4), one file per event, in the recorder's `out_dir` | `code/recorder.py:113` |
| `[R1-5]` Tokens-per-step is ALREADY resolved by a helper — do not recompute it | `code/run_kosu_a.py:383` `resolve_base_tokens_per_step(spec)`; it multiplies `resolve_base_micro_batch(spec) * BaseRunSpec().accum_steps * spec.base_seq_len`. The spec fields are **`base_micro_batch`** (may be `None` → frozen fill point) and **`base_seq_len`**; there is no `micro_batch`/`seq_len` on `_KosuASpec`. |
| `[R1-6]` The detector has **FOUR** refusal branches, not three | `relative_slowdown_detector.py:241` (insufficient drops — **the warmup case**), `:259` (reference not positive), `:271` (still improving), `:280` (gradient imbalance); `:288` is the fire. |
| `[R1-7]` Every reason string **embeds a formatted float** | `relative_slowdown_detector.py:236,254,268,276` — e.g. `f"only {len(drops)} drop(s)..."`, `f"...(reference {reference:+.6f})"`, `f"...ratio {ratio:.4f} > {threshold}"`. A histogram keyed on this text yields near-unique keys. |
| The tournament checks its deadline at BOTH the rung and the candidate loop | `code/tournament_recipe.py:586,644` |
| Production batch geometry is frozen and autofit is retired | `evolutionai/config/base_run.py:154,155` — `micro_batch=128`, `accum_steps=1`; `scripts/train_base.py:405-411` |
| `gpu` marker is registered globally | `pyproject.toml:71` |
| Experiment tests are NOT collected by bare `pytest` | `pyproject.toml:63` — `testpaths = ["tests"]`; the path must be given explicitly |

**Consequence the implementer must act on:** questions **4** and part of
**5** are ALREADY answered by `TournamentRecorder`. Do not add a second
recorder for them. The only genuinely missing telemetry is **per-round**.

---

## 3. Deliverable A — the round logger

A wrapper around the injected `SaturationDetector` that records one JSONL
row per round, then delegates. It must be a decorator/subclass living in
`experiments/`, injected by the harness — the engine calls it exactly
where it calls the detector today, so no engine change is needed.

### 3.1 Required behaviour

- Implements the `SaturationDetector` interface and forwards every call
  to the wrapped detector. The wrapped detector's return value is
  returned unchanged. **The wrapper must not alter any decision.**
- On each `should_grow(history=...)` call, after delegating, append one
  row to `<run_dir>/round_log.jsonl`.
- `note_growth_event(...)` is forwarded, and resets the within-segment
  round counter to 0.

### 3.2 Required columns (every row)

| column | source | why |
|---|---|---|
| `round_index_global` | wrapper counter | ordering |
| `round_index_in_segment` | wrapper counter, reset on `note_growth_event` | **load-bearing**: distinguishes whether the detector's reference window fell inside the 200-step warmup |
| `segment_index` | count of `note_growth_event` calls so far | groups rounds by segment |
| `val_loss` | `history[-1]` | raw signal |
| `drop` | `history[-2] - history[-1]`, `null` when history is too short | question 3 |
| `should_grow` | the delegated return value | question 2 |
| `reason` | `wrapped.natural.latest()["reason"]` **verbatim, not parsed, not normalised, not truncated** | the human-readable record; carries the actual numbers |
| `reason_code` `[R1-8]` | a **stable enum**: `insufficient_drops`, `reference_not_positive`, `nonfinite_loss_signal`, `still_improving`, `grad_imbalance`, `nonpositive_loss_drop`, `gate_closed`, `gate_inspection_error`, `fired`, or `unclassified` | question 2 — `reason` embeds floats (`[R1-7]`) so it cannot be aggregated. This column is what the histogram keys on. **Both columns are required**: verbatim for reading, code for counting. |
| `last_trigger` `[R1-3]` | `wrapped.last_trigger` | question 2 — the only source for the natural-vs-backstop split |
| `reference_drop` | `wrapped.natural.latest()["reference_drop"]` | question 3 — the denominator of the ratio; without it a surprising ratio cannot be diagnosed |
| `current_drop` | `wrapped.natural.latest()["current_drop"]` | question 3 |
| `ratio` | `wrapped.natural.latest()["ratio"]` | question 3 |
| `grad_cv` | `wrapped.natural.latest()["grad_cv"]` | question 2 |
| `grad_live_blocks` | `wrapped.natural.latest()["grad_live_blocks"]` | question 2 |
| `gate_ready` / `gate_open_streak` / `gate_confirmation_windows` | canonical trigger telemetry | proves that admission waited for terminal gate confirmation |
| `wall_clock_s` | monotonic seconds since the wrapper's first call | question 1 |
| `round_seconds` | delta since the previous row | question 1 |
| `peak_vram_reserved_bytes` | `torch.cuda.max_memory_reserved()`, `null` when CUDA is absent | question 5 |

### 3.2.1 How `reason_code` is derived `[R1-8]`

The wrapper cannot see which branch ran. It classifies from the reason
text using a documented prefix table. This is a heuristic, and the
safeguard is a test, not a hope:

| code | stable prefix of `reason` | branch |
|---|---|---|
| `insufficient_drops` | `only ` | `:236` |
| `reference_not_positive` | `no positive drop seen yet this segment` | `:254` (`[BUGFIX 2026-08-12]` reworded -- reference is now peak-tracked across the segment, not a frozen opening-window average; see `relative_slowdown_detector.py`'s `should_grow` docstring) |
| `nonfinite_loss_signal` | `non-finite loss signal` / `non-finite loss ratio` | invalid loss evidence |
| `still_improving` | `still improving:` | `:268` |
| `grad_imbalance` | `loss has flattened` | `:276` |
| `nonpositive_loss_drop` | `current loss drop is non-positive` | worsening/flat current window |
| `gate_closed` | `newest Lego gate is not terminally open` | admission barrier |
| `gate_inspection_error` | `gate inspection failed:` | broken gate evidence |
| `fired` | — (`latest()["fired"]` is `True`) | `:288` |

An unmatched string maps to `unclassified` and is counted; it is never
silently dropped and never guessed at.

**T3b (below) pins the original five detector branches; the additional
gate/health prefixes are pinned by their dedicated tests.** If any reason string is ever
reworded, that test goes red — which is the intended coupling.

Do NOT "solve" this by editing `relative_slowdown_detector.py` to emit a
code directly. That file is the artefact under measurement; changing it
changes what G5 measures.

### 3.3 Constraints

- In the standalone G5 harness, writing must not crash the run. A logging
  failure is caught, counted, and reported at the end; it never propagates
  into the growth loop. The production driver deliberately constructs the
  same logger with `strict_io=True`: there, a missing durable decision row
  is a fail-stop because continuing would permit an unobservable growth
  decision. The two modes are explicit; neither silently changes the other.
- Rows are flushed per row (the run may be killed; partial data must
  survive).
- `[R1-9]` **Pre-coerce, THEN dump.** `json.dumps(..., allow_nan=False)`
  **raises `ValueError`** on `NaN`/`±Inf` — it does not write `null`.
  The author's original wording had this backwards, and the consequence
  would have been silent data loss on exactly the rows question 2 needs:
  the warmup rows carry `ratio=None`/non-finite values, and under §3.3's
  swallow-and-continue rule the row would have been dropped without a
  trace. Required order: map every non-finite float to `None` first
  (`recorder.py:72` `_safe_float` / `:84` `_json_safe` already do this —
  reuse them, do not reimplement), then dump with `allow_nan=False` so a
  missed case is a loud failure rather than a `NaN` token.
- A row is never dropped. If serialisation still fails, write a row
  carrying `{"round_index_global": n, "_serialisation_error": "<repr>"}`
  so the gap is visible in the file itself.
- No CUDA sync in the hot path beyond what `max_memory_reserved()`
  already costs. If measurement overhead per round exceeds ~1% of the
  round, report it rather than silently absorbing it.

---

## 4. Deliverable B — the G5 harness

A script `code/g5_measurement.py`, single flag `--run-dir`, that:

1. Builds a G5 spec by `dataclasses.replace` on the PRODUCTION spec,
   changing **exactly two fields** and nothing else:
   - `growth_events = 2`
   - `total_ceiling_seconds = 4 * 3600.0`
   Every other value — `micro_batch`, `train_steps_per_round`,
   `growth_interval_seconds`, `tournament_rung_plan`,
   `tournament_budget_seconds`, thresholds, LR, optimizer — stays at its
   production value. **Minimum divergence is the point**: a number
   measured under a different configuration answers a different
   question, which is the exact error this whole gate exists to avoid.
   Any additional divergence must be justified in the file's docstring
   with the reason it cannot be avoided.
2. Wires Deliverable A around the `NaturalOrBackstopTrigger` the driver
   already injects (`[R1-2]` — the wrapper wraps the OUTER trigger and
   reads telemetry from `.natural`).
3. `[R1-1]` Constructs `KosuADriver` with the G5 spec and calls its
   `.run()`. There is no module-level `run(...)`; do not create one, and
   do not reimplement the loop.
4. On completion writes `<run_dir>/g5_summary.json`.

### 4.1 `g5_summary.json` — required contents

Computed from `round_log.jsonl` + the existing `event_log.jsonl` +
`TournamentRecorder` output. All five are **numbers or explicit
`"unmeasured"`**; none is a judgement.

- `tokens_per_second`: overall, and per segment. `[R1-5]` Tokens per
  round = `train_steps_per_round * resolve_base_tokens_per_step(spec)`
  — call the existing helper; never hardcode, never re-derive the
  formula, and never name fields that do not exist on `_KosuASpec`.
  `[R1-10]` **The first round of each segment must be excluded from the
  per-segment rate and reported separately as `boundary_round_seconds`.**
  That round's wall-clock contains the growth event — candidate
  generation, the whole tournament ladder, docking and the rollback
  gate — so folding it in understates throughput by an amount that
  varies with tournament cost. Reporting it separately also gives
  question 4 a second, independent reading of event wall-clock.
- `natural_trigger`: `{fired: bool, n_natural: int, n_backstop: int,
  code_histogram: {<reason_code>: count}}`. `[R1-8]` The histogram keys
  on `reason_code`, NOT on `reason` — verbatim reasons embed formatted
  floats and would produce one bucket per round. `n_natural`/
  `n_backstop` come from the `last_trigger` column (`[R1-3]`),
  cross-checked against the `trigger` field the driver already writes
  into `event_log.jsonl`; **if the two disagree, report both and mark
  the field `"inconsistent"` — do not pick one.**
- `round_drops`: per segment — count, mean, median, stdev, fraction of
  negative drops, and the ratio trajectory recomputed offline for
  `smoothing in {1,2,3}` from the logged `val_loss` series.
  **Recomputing offline is required** — the run itself must not be
  repeated three times to answer this.
- `tournament`: per event — wall-clock seconds, `degraded`,
  `rungs_planned`, `rungs_actually_run`, `peak_vram_bytes`. `[R1-4]`
  Read from **`tournament_event_NNNN.jsonl`** (`recorder.py:113`), one
  file per event, in the recorder's `out_dir`.
- `vram`: peak reserved per segment, and the max over the whole run.

### 4.2 Reporting, not deciding

`g5_summary.json` contains measurements only. The script MUST NOT emit
`PASS`, `FAIL`, `ADOPT`, `NOT_ADOPTED`, a recommendation, or a threshold
change. If a question could not be answered (e.g. the run stopped before
a second event), the corresponding field is the string `"unmeasured"`
with a sibling `"_why"` field giving the mechanical cause.

---

## 5. Test plan (binding — this defines the audit's scope)

Tests live beside the code and run with:

```
~/.venvs/evolutionai-mamba/bin/python -m pytest \
  experiments/growth_tournament/2026-07-30-live-tournament/code -q
```

CPU-only sandboxes use `-m "not gpu"`. Every test below is CPU-runnable
unless marked otherwise; the tiny-spec path (`TINY_SPEC`) exists for
exactly this and must be reused.

| id | claim | mutation that must turn it red |
|---|---|---|
| T1 | The wrapper is decision-transparent: for a scripted history, `should_grow` returns bit-identical results with and without the wrapper | make the wrapper return its own boolean |
| T2 | `round_index_in_segment` resets on `note_growth_event` and `segment_index` increments | remove the reset |
| T3 | `reason` is stored verbatim | apply any `.split()`, `.lower()` or truncation to the reason text |
| T3b `[R1-8]` | The prefix table maps all **five** codes correctly — the test drives the REAL `RelativeSlowdownDetector` into each of its four refusal branches (`:241,259,271,280`) and its fire branch (`:288`) and asserts the code | reword any reason string, or drop the `insufficient_drops` branch |
| T3c `[R1-3]` | `last_trigger` is captured per round and distinguishes `natural` / `backstop` / `None` — driven through a `NaturalOrBackstopTrigger` with an injected clock | read `last_trigger` once at the end instead of per round |
| T3d `[R1-2]` | The wrapper reads telemetry via `.natural.latest()` and works when handed a `NaturalOrBackstopTrigger` (which has no `latest()`) | call `wrapped.latest()` — must raise, not silently null the columns |
| T4 | A row is written per `should_grow` call — count matches exactly | drop a row, or batch writes |
| T5 | A logging failure (unwritable path) does not propagate in the standalone harness compatibility mode: the run completes and the failure count is reported | let the exception escape |
| T6 `[R1-9]` | A row whose `ratio`/`grad_cv` is `NaN` or `±Inf` is written with those fields as `null` and **the row is not lost** | remove the pre-coercion, leaving `allow_nan=False` to raise |
| T7 | The G5 spec differs from the production spec in **exactly** the two named fields — asserted by diffing the two dataclasses field by field | change a third field |
| T8 `[R1-5]` | Tokens-per-round follows the spec — asserted by driving the summary with a spec whose `base_micro_batch` differs and seeing the number change accordingly | hardcode 128 or 1.64M, or bypass `resolve_base_tokens_per_step` |
| T8b `[R1-10]` | The first round of each segment is excluded from per-segment tok/s and surfaced as `boundary_round_seconds` | include it in the rate |
| T9 | Offline ratio recomputation for `smoothing in {1,2,3}` reproduces the detector's own ratio for `smoothing=2` on the same series | change the offline formula |
| T10 | An unanswerable question yields `"unmeasured"` + `"_why"`, never a fabricated number or a verdict string | emit `0` or `"PASS"` instead |
| T11 (gpu) | End-to-end at TINY_SPEC scale on CUDA: `round_log.jsonl` and `g5_summary.json` both exist, are valid JSON, and the round count matches the rounds actually run | — |
| T12 `[R1-11]` | `evolutionai/` and `scripts/` are unmodified: `git diff --name-only $(git merge-base HEAD main)..HEAD` yields no path starting with `evolutionai/` or `scripts/` | touch any engine file |

T12 is not a formality. The single most common failure mode in this
repository is experiment logic leaking into the engine. `[R1-11]` The
original wording said "the base commit", which is not a thing this repo
defines; the merge-base against `main` is objective and computable
inside the worktree.

### 5.1 OUT OF AUDIT SCOPE `[R1-12]`

The list above **is** the audit's scope. The following are explicitly
NOT required, and an audit that fails the work for their absence is
applying a bar this SPEC did not set:

- Coverage of `evolutionai/`, `run_kosu_a.py`, `tournament_recipe.py`,
  `recorder.py` or `relative_slowdown_detector.py`. They are the
  artefacts under measurement, they already have their own suites
  (107/107), and this deliverable does not modify them.
- Any GPU test beyond T11. This machine has one card and the real
  measurement run is user-triggered; a test suite must not consume it.
- Performance/benchmark tests of the harness itself.
- Property-based or fuzz testing.
- Tests that assert anything about the *values* G5 measures. There is no
  expected value. A test asserting "the natural trigger fires" or "tok/s
  exceeds N" is a defect, not missing coverage.

This section exists because the previous pipeline on this repository
blocked at review with a moving bar. If a reviewer believes something
here belongs in scope, the correct action is to say so in the dossier —
not to fail the work for it.

---

## 6. Out of scope (do not do these, even if they look helpful)

- Changing any threshold, `smoothing`, batch size, LR, optimizer or
  scheduler.
- "Fixing" `RUN_SPEC.md` §4.2. Its staleness is known and deliberately
  deferred until after this measurement.
- Adding retention/top-k analysis, feature extraction, or any predictor.
- Backfilling or re-analysing the archived probe dataset.
- Running the real 24-hour Kosu A. **The GPU run is triggered by the
  human user, never by the pipeline.** Deliver the tool; do not start it.

---

## 7. REVISION 2 — two defects found by the FIRST REAL GPU RUN

The pipeline reached `align` and blocked. The requester then ran the full
suite on the production RTX 5060 Ti — the first execution on real
hardware, because every pipeline sandbox lacked CUDA.

**Result: 137 passed, 1 failed.** The failure is T11. Diagnosing it
surfaced a second, more serious defect in the path the human will
actually invoke.

Both are in `code/g5_measurement.py`. Neither is a science defect: the
measurement logic is correct and the tiny end-to-end run completed with
two commits, a valid `round_log.jsonl`, and a row count matching the
driver's completed rounds.

### 7.1 DEFECT 1 — `run_g5` writes one structure and returns another

`g5_measurement.py:217-222`:

```python
(run_dir / "g5_summary.json").write_text(
    json.dumps(_json_safe(summary), sort_keys=True, indent=2, allow_nan=False) + "\n", ...)
return summary
```

It WRITES the sanitised structure and RETURNS the raw one. `_json_safe`
(`recorder.py:88-89`) converts tuples to lists, so the two differ in type
wherever the summary holds a tuple. T11 asserts they describe the same
run and fails on exactly two keys — `engine_received` and `intended`
(the `tournament_rung_plan`) — tuple in memory, list on disk. The
captured assertion diff shows `[` vs `(` on those two keys and **nothing
else**.

**Required:** sanitise ONCE, then write and return the SAME object, so
the returned value is identical to the file by construction and is
guaranteed JSON-representable. **Do NOT fix this by loosening T11's
equality assertion** — the test is right, the code is inconsistent.

### 7.2 DEFECT 2 (HIGH) — `main()` re-serialises with a different policy

`g5_measurement.py:937-949`:

```python
summary = run_g5(run_dir, spec=spec, device="cuda")   # already wrote the file, sanitised
out_path = run_dir / "g5_summary.json"
out_path.write_text(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n", ...)
```

- **(a)** A redundant second write that OVERWRITES `run_g5`'s correct
  output with a serialisation that **omits `_json_safe`**. The file the
  human is left with is the unsanitised one.
- **(b)** `json.dumps(..., allow_nan=False)` **raises `ValueError`** on
  `NaN`/`±Inf`; it does not coerce. This is the exact mechanism
  `[R1-9]` corrected in the SPEC, reintroduced in the CLI path. If any
  non-finite value reaches the summary, `main()` raises **after the
  entire measurement run has completed** and the human loses the
  summary of a multi-hour GPU run at the final step.
  Non-finite values are plausible here, not hypothetical: the offline
  ratio recomputation for `smoothing in {1,2,3}` divides by a segment's
  opening drop, and `reference_not_positive`
  (`relative_slowdown_detector.py:259`) is a REAL branch that fires when
  a segment opens flat or rising — a zero or negative denominator.

`main()` carries `# pragma: no cover -- CLI dispatch, exercised
manually`. That is precisely why this survived the test gate, the
test-auditor and the ruthless-reviewer: **the entrypoint the human runs
is the one line of this module nothing executes.**

**Required:** `run_g5` OWNS the write. `main()` must not re-serialise —
it reports the path `run_g5` already produced. There must be exactly ONE
serialisation policy for `g5_summary.json` in this module.

### 7.3 Tests required by this revision

| id | claim | mutation that must turn it red |
|---|---|---|
| T11 | passes unchanged and unweakened | — |
| T13 | `main()` does not raise when the summary holds a non-finite float; the persisted field is `null` | restore the `json.dumps(summary, ...)` call in `main()` |
| T14 | `g5_summary.json` is written exactly ONCE per run — `main()` produces a file byte-identical to `run_g5`'s | add any second write in `main()` |

T13/T14 must exercise `main()` through its `argv`, not by calling
`run_g5` directly. The defect lives in `main()`; a test that never
enters `main()` cannot see it.

### 7.4 Scope reminder

`§5.1 OUT OF AUDIT SCOPE` still applies unchanged. This revision adds
two defects and three tests; it does not widen the audit bar.
`§0` still applies: no engine changes, no threshold/batch/LR/optimizer
changes, and **the production measurement run stays human-triggered —
do not start it.**

### 7.5 Accepted from the fix round (no action needed)

The `budget_expired` field added to `recorder.py:179,199` and
`tournament_recipe.py:727,750` is **correct and is kept**. The
requester verified it: `budget_expired` already existed as a local at
`tournament_recipe.py:711`, the change only surfaces it, the new kwarg
defaults to `None`, and no behaviour changes. It closes a real gap in
this SPEC's §4.1: `degraded` is set at FIVE sites
(`tournament_recipe.py:532,566,587,645,712`), only three of which are
deadline expiry, so `degraded` alone cannot answer G5's question 4.

### 7.6 ⛔ CORRECTION to §7.2 — the author's crash justification was WRONG

*(2026-08-03, found by `spec-critic 20260803-094604-1146594-7df23e` on
the follow-up fix SPEC; verified against the tree before acceptance.)*

§7.2 justified DEFECT 2(b) by claiming that the offline ratio
recomputation divides by a segment's opening drop, so
`reference_not_positive` supplies a zero denominator. **That mechanism
does not exist.** `_ratio_trajectory` (`g5_measurement.py:496-499`)
guards it explicitly:

```python
if reference <= 0.0:
    out.append(None)
else:
    out.append(current / reference)
```

`reference_not_positive` yields `None`, never a non-finite float.

Two consequences the author had not seen:

1. NaN-safety in this module comes from `_safe_float` / `_json_safe`
   (`recorder.py:72-90`), **not** from `allow_nan=False`. The latter is
   a **tripwire** — its job is to fail loudly if a value escapes
   `_json_safe` — not a coercion.
2. **Once DEFECT 1 is fixed, DEFECT 2(b) becomes unreachable**, because
   `run_g5` then returns the already-sanitised object. Any test that
   tried to reproduce the crash through `main()` would be a tautology:
   it could only go red by un-fixing DEFECT 1. The first draft of the
   fix SPEC asked for exactly that test; it was rejected and recast.

**What survives:** DEFECT 1, and DEFECT 2**(a)** — a second write under
a policy that does not sanitise. Live today (the file the human gets is
the unsanitised one) and a latent trap tomorrow. The severity framing of
2(b) was overstated; the redundant-write defect was not.

The fix is therefore specified against an INVARIANT rather than a crash:

> `g5_summary.json` is written **exactly once** per run, **through
> `_json_safe`**, and any non-finite value is persisted as `null`.

**Lesson (this is the third time on this file):** a claimed mechanism
must be read in the code before it is written into a SPEC. §7.2's
mechanism was plausible and wrong, exactly like REVISION 1's
`allow_nan` claim and the `xz_last` claim before it.
