# Faz 11 closure + Faz 12 serving/UI — the pre-long-run plan

Date: 2026-07-02. Status: PROPOSED (user directive: "Faz 11 and 12 must
be finished before the long base run; plan comprehensively first").
Governed by PLAN_EVOLUTIONAI_REBUILD.md (§A.3 rows 11-12, §A.6 D5, §3.8,
§3.9), the base plan (docs/plans/2026-07-02-base-plan.md) and the
NO KNOB CREEP rule. UI conventions from standing feedback: web-first
(every operation triggered from the UI), buttons-only (no hyperparameter
inputs), no manual tournament/growth trigger (arena/lineage are passive
displays).

## 0. Current state (verified by code read + test run, 2026-07-02)

- **Faz 11 is ~90% done and green.** `orchestration/state_machine.py`
  (EngineSM, WARM→GROW→DONE) and `orchestration/run_state.py`
  (RunStateCheckpoint: snapshot + CRN counters + batch plan) are real,
  wired through `scripts/grow.py --resume`, and byte-exact-resume is
  test-proven (`tests/integration/orchestration/test_resume_byte_exact.py`
  and 5 sibling files all pass). Two real gaps remain (§1).
- **Faz 12 is 0% — everything is a Phase-0 stub** raising
  NotImplementedError: `serving/app.py`, `tasks.py`, `commands.py`,
  `broadcaster.py`, all 8 route modules, `static/app.js` (2-line
  placeholder), `scripts/serve.py`, and both `inference/` modules.
  Nothing in the codebase reads `telemetry.jsonl` today.
- The long-run telemetry source of truth already exists:
  `scripts/train_base.py` writes `runs/<run>/telemetry.jsonl`
  (events: start / step / grad_rms_per_block / val+saturation report /
  checkpoint / saturation_stop / resumed / done) and already consults a
  `stop_flag` at the step boundary (train_base.py:420) — the exact D5
  attachment point for a UI stop button.
- FastAPI 0.138 + uvicorn 0.49 are installed.

## 1. Faz 11 closure (small, do first)

**F11-1 Mid-run growth checkpointing.** Today `run_state.pkl` is written
only after `session.run()` returns (grow.py:1439). A crash mid-growth
loses the whole run; a stop_flag stop writes state only at the end.
Change: grow.py saves a RunStateCheckpoint at every ROUND boundary
(after each commit/rollback decision), same path, atomic replace —
reusing `_save_run_state_checkpoint` verbatim. No new flags. TEST
(acceptance): run-A with max_rounds=N killed after round k via stop_flag
→ relaunch `--resume` → terminal state byte-equal to an uninterrupted
N-round run-B (extends the existing byte-exact test to the
interrupted-at-round-boundary case).

**F11-2 WARM leg exercised for real.** `EngineSM`'s WARM phase currently
advances a counter and discards the SegmentResult; every caller uses
warm_steps=0. Add an integration test with warm_steps>0 asserting (a)
the net's params CHANGE during WARM (real training), (b) WARM→GROW
transition fires at the target, (c) resume mid-WARM restores
`warm_steps_done` and continues to the same end state. If the test
exposes that WARM discards needed loop wiring, fix EngineSM minimally.

**F11-3 Cosmetic:** drop the unused `Any` in state_machine.py:93's
annotation (or import it); zero-behavior change.

Exit gate for Faz 11: the 3 items above + existing orchestration suite
green → flip PLAN_EVOLUTIONAI_REBUILD.md matrix row 11 to done.

## 2. Faz 12 design decisions (recorded before code)

**D-A Run execution model: detached subprocess, not in-process thread.**
TaskManager launches `scripts/train_base.py --run-dir …` (and later
`scripts/grow.py`) as a detached subprocess (own session id), records
`{pid, cmd, started_unix}` to `<run_dir>/task.json`, and RE-ATTACHES on
server restart by scanning `runs/` (pid liveness check). Rationale: a
multi-day GPU run must survive server restarts/redeploys; the JSONL
telemetry file is already the process boundary; byte-exact resume covers
crashes. This consciously deviates from the master plan's in-process
sketch — the D5 guarantee (commands never touch the model; the loop
reads a flag at the step boundary) is preserved via D-B.

**D-B Command channel: sentinel file, step-boundary graceful stop.**
`commands.py`'s CommandBus writes `<run_dir>/STOP` atomically; the
runner's existing stop_flag closure additionally checks that file
(time-cached, ≤1 stat/second) and trips exactly like the saturation
stop: closing checkpoint + `done` event + exit 0. `--resume` continues
byte-exact. Buttons therefore are: **Start** (enabled only when no task
is alive), **Resume**, **Stop** — nothing else. No pause (stop+resume IS
pause here), no rollback button for the base run (rollback is a growth
concept; the grow-run panel gets it later through GrowthController's own
stop/rollback path, still no manual growth trigger).

**D-C Broadcast: WebSocket tail of telemetry.jsonl.** Broadcaster
follows the file (offset-based), pushes each JSON line to subscribers of
`/ws/runs/{run_id}`; on connect it replays from a client-supplied offset
so charts backfill without a second code path. REST mirror
`GET /api/runs/{run_id}/telemetry?after_line=N` for non-ws fallback and
tests. The UI never parses anything the runner didn't already emit.

**D-D Static UI: single page, zero external dependencies.** Vanilla JS +
canvas charts (no CDN — the box may be offline and CSP stays strict).
Buttons-only; zero input fields for hyperparameters (standing rule).
Code/comments/identifiers English per §3.9-B; user-visible label
STRINGS are Turkish (display data, same exemption as tokenizer test
strings — the operator is Turkish and will watch this for days).
Panels: run picker (runs/ scan) · live loss + val curves · progress
bar toward `target_tokens` with ETA · steps/sec + VRAM · checkpoint
list with ages · saturation panel (the 4 pre-registered conditions as
traffic lights + `xz_rel_dist` trend for the human freeze decision) ·
per-block grad-RMS bars (F0-6 event) · event log tail.

**D-E Inference policy: never poison the pinned plan.** `inference/
generate.py` (top-k / nucleus / no-repeat-ngram) + `chat.py` land as
real implementations; the inference route loads the newest checkpoint of
the selected run. Device rule (fixed, not a knob): CPU whenever ANY
tracked task is alive (a 40M model generates fine on CPU; the training
GPU stays untouched at its ~14 GB fill), CUDA when the box is idle.

**D-F Path-traversal guard (Faz 12 acceptance).** Every route parameter
that names a run or file resolves strictly inside `runs/` (resolve() +
is_relative_to, reject symlink escapes) — one shared helper + dedicated
tests (traversal attempts, absolute paths, symlink).

**D-G Entrypoint.** `scripts/serve.py` becomes real: uvicorn on a fixed
host/port constant (127.0.0.1:8710) — flagless (No Knob Creep; change =
edit the constant deliberately). `create_app()` takes its dependencies
(TaskManager, CommandBus, Broadcaster, runs root) pure-DI. REVISED
(2026-07-02, during implementation): the serving composition root is
`scripts/serve.py` itself, NOT a wiring builder — the import-linter
layer contract puts `serving` ABOVE `orchestration`, so
`orchestration/wiring.py` cannot import serving modules. Tests compose
the same graph directly (TestClient).

**D-H Runner telemetry additions (BEFORE the long run so day-0 is
recorded).** train_base.py's 50-step `step` event gains
`steps_per_sec`, `vram_reserved_gb`, `consumed_tokens`, `elapsed_s`.
Pure telemetry, no behavior change; the byte-exactness of training is
untouched (no extra CUDA syncs beyond the existing cadence — reuse the
values already materialized at the step boundary).

## 3. Layering + gates (unchanged rules, made explicit)

- serving imports ONLY orchestration + core (+ config type for paths);
  routes get everything via `create_app(deps)`; concrete instantiation
  only in wiring. import-linter already enforces layer direction — add
  the serving contract if absent.
- The step loop stays owned by TrainLoop; serving/commands never touch
  net/optimizer/CUDA (D5). Enforced by construction (subprocess
  boundary) + a test asserting commands.py imports no torch.
- Naming gate, layering test, import-linter must be green at every
  commit of this plan (external `docs/audits/2026-07-02-perf-audit.md`
  violation stands apart, per user instruction — do not touch).

## 4. Order of work (each item = one reviewable commit, tests included)

USER DIRECTIVE (2026-07-02): everything OUTSIDE the web UI completes
FIRST; the web interface (serving/ + static/ + serve.py) is the LAST
block. Ordering below reflects that.

**Block A — non-web (do first):**

1. **F11 closure** — §1 (round-boundary checkpoint + WARM test + nit).
2. **Runner side** — D-H telemetry fields + D-B STOP sentinel in
   train_base.py (and the same stop_flag hook in grow.py's session.run
   call); unit tests for the sentinel (tmp run_dir, fake clock).
3. **Inference** — generate.py + chat.py implementations (+ unit tests:
   greedy/topk/nucleus/no-repeat determinism on a fixed tiny net);
   device rule D-E lives here (web route added later merely calls it).

**Block B — web (last):**

4. **Serving core** — TaskManager (spawn/attach/liveness), CommandBus,
   Broadcaster (file-follow), `create_app` + `build_serving_app`,
   routes: `runs` (list/detail), `train` (start/resume/stop/status),
   `telemetry` (REST + ws). Full TestClient coverage with a synthetic
   run_dir fixture + fake runner script that emits telemetry and honors
   STOP — the whole button flow tested without a GPU.
5. **Dashboard UI** — D-D panels + buttons against the real endpoints.
6. **Inference + secondary routes/panels** — inference + tokenizer
   routes and chat panel; data (manifest + corpus stats), verify (gate
   statuses), signals (grad-RMS history), lineage + arena (passive
   readers of grow-run telemetry/run_state; empty-state until a growth
   campaign exists).
7. **Entrypoint + e2e** — serve.py real; e2e GPU test: start server,
   press Start on a REAL train_base run, watch live telemetry for ~2-3
   min, press Stop (STOP sentinel → closing checkpoint), press Resume,
   verify byte-exact continuation; then gates + master plan matrix rows
   11-12 flipped to done.
8. **Launch** — start the long run (`runs/base/main`) FROM THE UI; the
   base plan's Phase 2 begins. Distance-aware Stage-1 passive telemetry
   rides this run as already planned.

## 5. Acceptance (mechanical)

- Faz 11: interrupted-growth resume byte-exact test green; WARM-leg test
  green.
- Faz 12: UI button flow e2e green on GPU (start→stop→resume real run);
  path-traversal tests green; import-linter/naming/layering green;
  server restart mid-run re-attaches and the dashboard keeps streaming.
- The long run is launched from the UI and its dashboard shows live
  loss/val/VRAM/throughput/saturation within one eval cadence.
