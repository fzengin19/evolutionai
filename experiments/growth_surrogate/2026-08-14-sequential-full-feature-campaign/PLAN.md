# Plan: full-feature data collection on the REAL sequential (arm C) growth
# system, at scale 0.5 (2026-08-14)

Status: DRAFT -- analysis only, no code touched yet. Written for review
before any implementation step, per explicit instruction.

## 0. What this plan is answering

The old `growth_surrogate/2026-07-06-probe-discrimination` campaign (scale_1,
scale_5, scale_10) built a genuinely comprehensive per-candidate telemetry +
feature system (protocol.md's M1-M7) and collected a lot of data with it. The
user wants that SAME comprehensive collection running on the CURRENT
sequential/chained growth system (arm C: `KosuADriver`, real Legos docked
one after another, not just short isolated probes), starting from scratch,
growing through 6 Legos, at a smaller scale (0.5) for speed. This file
inventories exactly what that system measures, what already works on arm C's
current code, what is broken, and what needs adapting -- before writing a
single line of new code.

## 1. BLOCKING PREREQUISITE: the tournament has never produced real candidates

Found and reproduced today (session log, not repeated in full here): every
tournament event so far (`runs/kosu_a_gateless_debug_v2/results/tournament_
event_*.jsonl`) shows `candidates_probed: 0`, `candidate_shortfall: 50`,
`fallback: "rotation"`. The candidate generator (`random_legos.generate`,
reused from THIS old harness) sometimes proposes `attention: "gdn"`, which
needs the `flash-linear-attention` package -- not installed until today. The
FIRST such candidate's construction raises `ImportError` INSIDE `generate()`,
which is not caught per-candidate -- it aborts the WHOLE 50-candidate batch,
caught by `tournament_recipe.py`'s outer `except Exception` (line ~541),
silently falling back to a 3-preset rotation (`A_seq`/`B_ctx`/`C_hybrid`).
Every Lego docked in this entire investigation (v1 through v4, 5 commits)
was therefore a coin-flip-free ROTATION pick, never a real competition, and
NO per-candidate telemetry was ever generated to log in the first place.

`flash-linear-attention` is now installed (user action, this session) --
this may already fix `gdn` candidates. But the underlying ROBUSTNESS gap is
real regardless: ANY single candidate's construction failure (not just
`gdn`) still aborts the entire batch today. This plan's step 0 (before any
data collection) is:
  1. Verify `gdn` candidates now build (`fla` import succeeds).
  2. Make `generate()`'s per-candidate construction failure NON-FATAL:
     catch, skip that one candidate, log the skip reason, continue --
     matching `protocol.md`'s own "conservative elimination: reject only
     objective-broken, never let one bad candidate kill the batch" principle,
     which the current code violates at the BATCH level (not just per
     candidate).
  3. Add a loud, impossible-to-miss check that a real campaign run FAILS
     (not silently falls back) if `candidates_probed == 0` for more than
     one event in a row -- so this exact failure mode can never again run
     for 5 straight commits unnoticed.

Nothing else in this plan is meaningful until step 0 is verified GREEN on
real GPU.

## 2. Feature inventory (measured today, not guessed)

`feature_registry.py` (`FEATURE_REGISTRY_ID = "growth_predictor_features_4"`)
is the single source of truth. Directly counted:

**143 total feature records, 119 predictor-eligible, 10 storage-only**,
across 9 families:

| family | count | what it covers |
|---|---:|---|
| nuisance | 40 | base/context provenance -- scale, param count, tokens, corpus, tokenizer, optimizer config, batch plan, base val-loss/slope/saturation |
| loss | 33 | CRN base-vs-grown probe series + derived stats (slope, spike, drop-per-Mparam/second/VRAM/optimizer-MB) + the 5 `broken.*` deterministic flags |
| gradient | 21 | island grad-RMS series (whole-island + per-layer) + summary stats (median, slope, cv, log10-range, alive-ratio) |
| gate | 11 | learnable-gate value series + summary (initial/final/min/max/slope/boundary-hit-fraction) |
| optimizer | 11 | SF-NorMuon `xz_rel_dist`/lr series + distance-summary stats |
| cost | 9 | step time, peak VRAM, optimizer-state bytes, flops/token, tokens-to-target |
| genome | 8 | candidate spec identity -- depth, param count/fraction, gate type, architecture hash, generator seed/rule/mutation family |
| selection | 6 | predictor-training bookkeeping -- selection reason, decision id, predicted rank, cohort membership |
| retention | 4 | anchor-observation (does an OLDER frozen Lego still perform on held-out losses) |

(User's "100 mü 33 mü" question: neither alone -- 143 total; "33" matches
the `loss` family exactly, which is likely what the CLAUDE.md memory note's
"33+ prob metriğinin tamamı" refers to.)

## 3. What already exists and works on arm C's CURRENT code (verified by reading, not assumed)

- `tournament_recipe.py`'s `_evaluate_candidate` already runs the REAL CRN
  base-vs-grown probe (`self._runner.probe(...)`) for every candidate at
  every rung -- this produces the raw material for the entire `loss` and
  `gradient` families (`crn_base_loss_series`, `crn_grown_loss_series`,
  `island_grad_rms_series`, etc.) TODAY, unmodified.
- `recorder.py`'s `TournamentRecorder.record_candidate(...)` is ALREADY
  called once per candidate per event (`tournament_recipe.py` line ~715),
  writing a `"row_kind": "candidate"` row to the SAME
  `tournament_event_NNNN.jsonl` file the summary row lands in. This is
  M6 (the sample logger) -- built, wired, just never fed a real candidate
  because of SS1's bug.
- `metrics.py`'s `all_features(tel, broken=...)` is a PURE function (no
  `evolutionai` import) that computes essentially the entire `loss` +
  `gradient` + `optimizer` feature families FROM a raw `tel` dict in one
  call. `gate_summary([])` (and by extension every gate feature) already
  degrades gracefully to all-`None` on an empty series -- confirmed by
  reading the function, not assumed -- so gateless candidates do NOT need a
  special code path here, they naturally report "not applicable".
- Per-round `optimizer.x_norm` / `optimizer.xz_rel_dist` are already emitted
  in base-phase telemetry (`grad_rms_per_block` events) -- the raw source
  for the `optimizer` family exists, just is not currently captured during
  growth-phase candidate probes' logging path (needs threading through, not
  inventing).
- `cost.step_time` / `cost.peak_reserved_memory_bytes` equivalents are
  already logged per round in `round_log.jsonl` (`round_seconds`,
  `peak_vram_reserved_bytes`) -- reusable directly.

## 4. What needs real adaptation (not a rewrite)

- **`gate` family (11 features):** structurally inapplicable to
  `GatelessResidualMaskedBlock` (no scalar gate). Per SS3, these degrade to
  `None` automatically via the existing pure functions -- no crash, but ALSO
  no signal. Open question for the user: add a PARALLEL family
  (`residual_proj_summary`, mirroring `gate_summary`'s shape: initial/final/
  min/max/slope of `residual_proj.weight.norm()`) as the gateless analogue,
  or leave the 11 gate features genuinely empty for this arm and treat the
  new `residual_proj_summary` as an ADDITION (143 -> 143 or ~150 total
  fields) rather than a substitution? This directly reuses this session's
  earlier shadow-telemetry work (`shadow_metrics_fn`), which already
  collects `residual_proj_norms` per round -- extending it to the per-
  CANDIDATE (tournament) granularity, not just the per-round (post-commit
  training) granularity it has today.
- **`nuisance` (provenance) family:** the FIELD NAMES are reusable, but each
  one needs to read from arm C's actual live objects (`self.spec`,
  `self._session`, `self.base_spec`) instead of the old harness's
  `base_loader.py`/`M1` objects. Mechanical, not risky -- a mapping table,
  not new logic.
- **`selection` family (6):** predictor-training bookkeeping
  (train/holdout/confirmatory split labels) -- only meaningful once a
  predictor-training question is live again. Log the FIELDS as null/not-yet-
  assigned for this campaign; do not build the splitting logic now (out of
  scope per the project's own "Phase 3 predictor is explicitly gated"
  rule, which still holds).
- **`retention` family (4):** "does an older frozen Lego still perform" --
  arm C already HAS a live regression/rollback mechanism
  (`regression_margin`, `val_regression_eps`, `regression_rollback_enabled`,
  visible in every `config_field_audit` this session has already logged).
  This family should read FROM that existing mechanism's own periodic
  checks, not duplicate it.

## 5. Scale decision: 0.5

`scale_profile.resolve_scale(0.5)` is a real, supported call (only
non-positive/non-finite scales raise) -- confirmed by direct invocation this
session: target ~2,868,215 params (vs. scale_1's ~5,736,431 in this same
measurement basis -- note this basis differs slightly from the
CLAUDE.md-cited "scale_1 = 8,896,146", likely a base-only vs. built-with-
Lego-composition distinction; worth a one-line reconciliation before
quoting scale_0.5's number as final, not a blocker). This is a real,
non-anchor scale resolved via `scale_planner`'s param-targeted architecture
search (CPU-only counting, not a training cost) -- roughly HALF of
scale_1's target, i.e. meaningfully faster per round without inventing a
new scale mechanism.

## 6. Proposed campaign shape (not yet run)

1. Fix SS1 (tournament robustness) and verify GREEN on real GPU (a short
   forced-tournament smoke test, NOT a full campaign) BEFORE spending any
   real campaign compute.
2. Wire `metrics.all_features(tel)` into the SAME point `record_candidate`
   is already called from (`tournament_recipe.py` `next()`), so every
   candidate probed at every rung of every event gets the FULL feature
   dict persisted, not just the raw `tel`. Additive to the existing call,
   not a new logger (reuse M6, do not build a parallel writer).
3. Decide SS4's gate-vs-residual_proj_summary question with the user before
   building it.
4. Launch a FRESH (not resumed) sequential growth run at scale=0.5, same
   `KosuADriver` + `GatelessResidualMaskedBlock` + `TokenFloorGatedTrigger`
   + smoothing=4 admission path already validated this session, targeting
   6 growth events (`growth_events=6` or higher with an explicit stop
   after the 6th commit).
5. Verification discipline ("kusursuz olmalı" -- must be flawless): the
   loud SS1.3 check must show `candidates_probed > 0` for every one of the
   6 events in the run's own logs before this campaign's data is trusted
   for anything -- a repeat of today's silent-fallback bug would not be
   caught any other way. Tier 1 (torch-free unit tests on the new
   `all_features` wiring) before Tier 2 (real GPU verification) before
   the real campaign, per this project's standing discipline.

## 7. Rough sizing (order of magnitude, to set expectations before running)

Default `tournament_candidate_pool_size=50`, `tournament_rung_plan=
((50,50),(10,125),(3,400))` -- if a full campaign of 6 events actually runs
every planned candidate (no early degradation), that is up to
`(50+10+3) x 6 = 378` candidate-rows, each carrying the ~143-field record.
Real wall-clock will be dominated by rung 3's 400-step probes x however many
candidates survive to that rung x 6 events -- this needs an actual timing
measurement from the SS1 smoke test (step 6.1) before committing to the
full 6-event campaign, not a guess.

## 8. Open questions for the user (before any code is written)

1. SS4: build the `residual_proj_summary` gateless-analogue family now, or
   leave the 11 `gate` features empty and revisit later?
2. SS6.4: `growth_events=6` exactly, or "at least 6, keep going if healthy"
   (matching this session's earlier `growth_events=8` cap pattern)?
3. Confirm scale=0.5 (not 1.0, not something else) is the right size for
   THIS specific data-collection campaign's goal -- SS5's number is a
   measurement, not yet a decision.
4. Is the retired `runs/kosu_a_gateless_debug_v2` (5 Legos, all via the
   fallback-rotation bug, per SS1) still worth keeping as a diagnostic
   record, or should this fresh scale-0.5 campaign be the sole
   forward-going arm C dataset from here?
