# SPEC — ladder-transfer ablation: does raw drop need more features?

**Type:** offline analysis only. **NO GPU. NO training. NO new probes.**
Reads two existing JSONL files, writes one JSON report + stdout tables.

**Kill condition is stated up front and is binding** (see §8). This is
ONE bounded measurement, not a program. Three council members and two
independent audits all put the expected value at LOW; the point of the
measurement is to close the question, not to find a win.

Full background and every number quoted here:
`findings_2026-08-02_feature_enrichment_audit.md` (same directory).

---

## 1. Question

At the tournament's first cut, candidates are ranked by RAW LOSS DROP
(`features.loss_drop_vs_base_last_window`). Does adding

- `candidate_genome.depth`, and
- two optimizer-distance-normalised features (§4),

produce a ranking that transfers BETTER to the next ladder rung than raw
drop alone?

"Transfers better" = higher Spearman rho against the candidate's raw drop
measured at the NEXT horizon, on a held-out generation.

---

## 2. Hard constraints (violating any of these fails the build)

1. **Extend `code/analyze_dataset.py`.** Do NOT create a new analysis
   script. A new sub-command / flag on the existing script is correct.
   Helper functions may live in a new module next to it if
   `analyze_dataset.py` would otherwise grow unreadable, but the ENTRY
   POINT is `analyze_dataset.py`.
2. **Never modify `results/**/dataset.jsonl`.** Read-only. No backfill,
   no enriched copy, no rewrite.
3. **Never touch the feature registry.** `feature_registry.py:24`
   (`FEATURE_REGISTRY_ID`) and the hardcoded literal at
   `campaign_schema.py:435` stay exactly as they are. The two new
   features are computed IN MEMORY inside the analysis. Registry bump and
   backfill happen only if this measurement passes, as a separate job.
4. **CPU only.** Must run without CUDA. Do not import torch if avoidable;
   if a helper pulls it in transitively that is acceptable, but no tensor
   work.
5. `experiments/` may import `evolutionai/`; never the reverse. Nothing
   in `evolutionai/` may be modified.
6. No new config knobs beyond the CLI flags in §7.

---

## 3. Cohort — the part that makes the measurement valid

The "did this candidate get promoted" label IS circular: promotion to the
next rung is decided by a composite computed from the candidate's own
preceding row (`autonomous_data_loop.py:119-125`,
`promotion_policy.py:206-219`).

It is NOT circular for candidates drawn into the next rung by a seeded
uniform random draw. Therefore:

**Include a paired (N50, N125) observation ONLY IF the HIGHER-horizon row
has** `selection_context.selection_reason` **in**
`{"outcome_blind_audit", "birth_random_audit"}`.

**Explicitly EXCLUDE** `ranked_promotion`, `bottom_audit`,
`initial_generation`.

Three details that must be respected:

- 🔴 The field is `selection_context.selection_reason`. It is **NOT**
  `selection_context.source` — `source` records generator provenance
  (`least_seen` / `random`) and querying it for `"outcome_blind_audit"`
  returns **zero rows**. This exact mistake was made during the audit.
  §9 requires a regression test for it.
- The draw is uniform over rows that already passed the health gate
  (`not objective_broken`, `promotion_policy.py:183-184`). This is
  correct, not a defect: production also ranks only health-gated
  survivors, so the cohort matches the decision being improved. State
  this in the report header so no reader over-claims "unbiased".
### 3.1 ONE cohort helper — resolving a contradiction in the first draft

`analyze_dataset.py:397-416` already classifies cohorts with a SUBSTRING
predicate (`"blind" in reason or "birth" in reason`). This SPEC specifies
an EXACT SET. The first draft said "reuse that logic" while also giving
the exact set — a real contradiction, flagged by the spec critic.

**Resolution.** Introduce exactly ONE shared helper, e.g.
`is_unbiased_reason(reason: str) -> bool`, defined as the EXACT set
membership `reason in {"outcome_blind_audit", "birth_random_audit"}`.
Refactor the existing call site at `analyze_dataset.py:397-416` to call
it, so there is one definition and not two. This is a pure refactor: on
the observed reason vocabulary the two are equivalent (the other three
reasons — `initial_generation`, `ranked_promotion`, `bottom_audit` —
contain neither substring). A test must PIN that equivalence on the real
data so a future reason string cannot make them diverge silently (§9 T9).

### 3.2 Horizon fence

Pair **(N50, N125) ONLY**. `analyze_dataset.py:376-391` pairs ADJACENT
horizons and `N` takes four values (50/125/400/1000), so reusing it
unfenced would silently pull in (125,400) and (400,1000) pairs. Those
horizons are out of scope (§10). Fence explicitly and assert the fence.

### 3.3 Measured cohort census (verify against these)

Candidates having BOTH an N50 and an N125 row, restricted to the
unbiased reasons, measured 2026-08-02:

| scale | usable generations | per-generation unbiased pairs | total |
|---|---|---|---|
| scale_1 | 10 (ids 0-5, 7-10) | 52-56 | **546** |
| scale_5 | 2 (ids 0, 1) | 54, 55 | **109** |

If the implementation produces materially different numbers, STOP and
report — do not silently "fix" it.

### 3.4 🔴 n_generations is computed at RUNTIME, never hardcoded

The raw generation counts are **scale_1: 12, scale_5: 3** — NOT 10 and 2.
The difference is that some generations are INCOMPLETE: scale_1 gen 6
(80 rows) and gen 11 (193 rows), and scale_5 gen 2 (340 rows), contain
**no N125 rows at all**, so they yield no pairs.

Therefore: determine the usable generation set by ACTUALLY PAIRING, then
report both numbers — total generations present and generations
contributing pairs — and list the excluded ids with the reason. Never
write `10` or `2` as a literal anywhere. The power narrative in §6/§8
must read the runtime value.

Pairing key is `candidate_id` within `(generation_id, N)`, as
`analyze_dataset.py:376-391` already does.

---

## 4. Features

### Baseline (model A) — "raw"
`features.loss_drop_vs_base_last_window` at N50. No fitting; the ranking
IS this value, descending.

### Model B — "raw + depth"
Adds `candidate_genome.depth` (integer, observed 1..4).

Rationale: depth is NOT currently in the `features.*` block at all, and
roughly 25% of candidates are depth 1 while ~49% are depth <= 2. Any
gradient-structure feature risks being a better DEPTH estimator rather
than a structure signal. Model B is therefore the honest baseline that
model C must beat — beating model A alone proves nothing.

### Model C — "raw + depth + optimizer-distance ratios"
Adds exactly two features, both computed from fields already present in
every row:

    xz_last = features.optimizer_distance_summary.last
    loss_drop_per_xz  = features.loss_drop_vs_base_last_window / xz_last
    gate_change_per_xz = features.gate_summary.absolute_change / xz_last

`xz_rel_dist` is the relative distance the optimizer actually travelled.
It is the ONLY proposed normaliser that is not size-based, and it targets
raw drop's real failure mode: a cheap loss drop bought with an enormous
optimizer step.

**Division guard — corrected claim.** The first draft asserted that
`xz_last` is 0.0 in some recorded rows. **That was FALSE**, caught by the
spec critic and re-verified: `optimizer_distance_summary.last <= 0`
occurs in **0 of 7,819** scale_1 rows and **0 of 1,850** scale_5 rows,
with no missing values. The confusion was with
`optimizer_distance_summary.min`, which IS 0.0 in every row because the
distance series starts at zero.

The guard is still REQUIRED as defensive code — but the SPEC must not
pretend it fires on this data:

- When `xz_last <= 0` or is missing, the derived value is **NaN** —
  never 0, never imputed, never a filled constant.
- Rows with NaN in a required feature are dropped from that model's fit
  AND from that model's rho; the drop count is reported per generation.
- **Expected drop count on the current two datasets: ZERO.** The report
  must state the observed count explicitly so a non-zero value is
  visible as a surprise rather than absorbed silently.
- T5 (§9) therefore tests the guard on a SYNTHETIC row, and must assert
  that the real-data drop count is 0 — otherwise the guard's test would
  be the only thing proving a code path that never runs.

### 🔴 Explicitly FORBIDDEN as a feature: `loss_drop_per_param`
i.e. `features.loss_improvement_per_mparam` and any re-derivation of it
(`loss drop / trainable_param_count`, `/ lego_param_frac`, etc.).

Reason — this is structural, not a redundancy argument: that quantity is
the FIRST TERM of the composite that decided which candidates got a
higher-horizon row at all
(`z(loss_improvement_per_mparam) + 0.5*z(improvement_acceleration) +
0.3*island_grad_alive_ratio - 0.5*z(max_loss_spike_pct)`,
`autonomous_data_loop.py:119-125`). Evaluating it as a predictor means
evaluating the mechanism that shaped which rows exist. It is excluded by
construction. Do not "test whether it helps".

---

## 5. Target (label)

`features.loss_drop_vs_base_last_window` of the SAME candidate's **N125**
row.

This is a genuinely independent measurement: each higher-horizon row is a
fresh probe run against a freshly reloaded base
(`phase1_gonogo.py:146-175`, "Fresh base per dock (independence)"). It is
not copied or derived from the N50 row.

---

## 6. Statistics — this is the part most likely to be got wrong

Generations are NOT interchangeable: each generation probes a DIFFERENT
base checkpoint, and the recorded per-generation rho at scale_1 already
swings from +0.277 to +0.694. **A single pooled rho over all 500 rows is
WRONG and must not be produced as the headline number.**

### 6.1 Within-scale: leave-one-generation-out

For each scale independently:

1. For each generation g (held out in turn):
   - fit the model on the cohort rows of ALL OTHER generations,
   - predict scores for generation g's cohort rows,
   - compute Spearman rho between predicted score and the N125 target,
     **within generation g only**.
2. This yields one held-out rho per generation per model.
3. Compare models by **paired per-generation differences**
   (rho_C - rho_B, rho_B - rho_A, rho_C - rho_A), one pair per
   generation.
4. Report the mean paired difference and a **pinned** interval — the
   first draft left this as "e.g.", which made the verdict
   implementer-dependent. The verdict uses:
   **bootstrap percentile 95% CI, resampling GENERATIONS (not rows),
   10,000 resamples, `numpy.random.default_rng(0)`.**
   Additionally report the Wilcoxon signed-rank p-value over the same
   paired differences as a secondary, non-deciding statistic.
   Report `n_generations` (runtime value, §3.4) next to every interval.

Model A ("raw") requires no fitting — its score IS the raw drop. Keep it
that way. The asymmetry is intentional and is the production question:
does adding features, including the cost of estimating their weights,
beat simply using raw drop?

**Power — read the RUNTIME value (§3.4), do not hardcode:**
- scale_1 currently yields **10** pair-contributing generations (of 12
  present) → 10 paired differences. This is the VERDICT-BEARING test.
- scale_5 currently yields **2** (of 3 present) → 2 paired differences.
  **DIRECTIONAL READ ONLY**, labelled as such everywhere it appears.
- **Rule, not a number:** if a scale contributes fewer than 5
  pair-contributing generations, the bootstrap CI is NOT computed for it
  and its results are emitted as `DIRECTIONAL_ONLY`. Under today's data
  that rule makes scale_5 directional automatically — which is the point:
  the behaviour follows from the data, not from a literal in the code.
  Do not let scale_5 decide anything.

### 6.2 Cross-scale transfer

Fit each model on ALL scale_1 cohort rows; score each scale_5 generation;
report rho per scale_5 generation. **2 values — directional only**, same
labelling rule.

This is the project's actual open question (a ranking must work at scales
where it was not fitted), so report it even though it cannot carry a
verdict at this sample size.

### 6.3 Model class

**Corrected from the first draft**, which said "rank-transformed within
generation, then standardised using training-fold statistics only" — the
spec critic correctly called that self-contradictory, since a held-out
generation has no training statistics of its own.

**Pinned transform.** Each feature is converted to its rank WITHIN its
own generation, then divided by that generation's row count to land in
(0, 1]. Ranks are inherently within-group, so this needs NO training-fold
statistics and leaks nothing: the held-out generation is transformed
using only its own rows, exactly as the training generations are. Ties
get average ranks. No further standardisation is applied.

**Pinned model.** Ridge regression, **alpha = 1.0**, fitted on the
(0, 1]-scaled ranks, intercept fitted. No hyper-parameter search —
tuning at this sample size would leak. Alpha is reported in the output.

Rationale for ridge over a tree ensemble: ~490 training rows and at most
4 features; the evaluation metric is rank-based; xgboost would overfit.
Do NOT use xgboost as the primary. An xgboost variant MAY be reported as
a clearly-marked SECONDARY check that does not affect the verdict.

Model A ("raw") is not fitted at all — its score is the raw drop itself.

---

## 7. Interface

🔴 **Paths corrected.** The first draft wrote bare `code/...` and
`results/...`, which do not exist from the repository root — the spec
critic's first finding. Everything lives under

    experiments/growth_surrogate/2026-07-06-probe-discrimination/

**Working directory is that experiment directory.** The command is:

    cd experiments/growth_surrogate/2026-07-06-probe-discrimination
    python code/analyze_dataset.py ladder-ablation \
        --scale-1 results/scale_1/dataset.jsonl \
        --scale-5 results/scale_5/dataset.jsonl \
        --out results/ladder_ablation_2026-08-02.json

Defaults must point at those two relative paths so the bare sub-command
works from that directory, and the code must resolve them relative to the
SCRIPT's own location (not the process CWD) so it also runs from the repo
root. No other flags unless genuinely required; if one is, justify it.

### Required output

Both a human-readable stdout table and the JSON file, containing:

1. Cohort census per scale per generation: rows entering, rows dropped
   for NaN (per model), final n. A generation with n < 10 must be marked
   `LOW_N` in the output.
2. Per-generation held-out rho for models A, B, C.
3. Paired differences with mean, SE, and interval; n_generations shown.
4. Cross-scale transfer rho per scale_5 generation, labelled
   `DIRECTIONAL_ONLY`.
5. The fitted ridge coefficients per fold (so a reader can see whether
   the added features got any weight at all, or were shrunk to ~0).
6. A verdict line evaluating §8 mechanically.

---

## 8. 🔴 Kill condition (binding — write it into the report text)

**If the mean paired per-generation difference `rho_C - rho_B` at
scale_1 is not positive with an interval excluding zero, the 11-feature
line is CLOSED. No iteration, no re-tuning, no "try one more feature."**

Report the outcome honestly in all three possible forms:

- C beats B with interval excluding zero → the two xz features earn a
  registry bump + backfill, as a SEPARATE follow-up job.
- C does not beat B → line closed. Say so plainly.
- The interval includes zero and the sample cannot separate them → write
  **UNDECIDED**, and say exactly what would settle it (more generations,
  not more rows per generation). **Do NOT convert an unmeasurable result
  into a negative verdict** — that specific error has been made twice in
  this project and is called out in `CLAUDE.md`.

Also report `rho_B - rho_A` separately. If depth alone accounts for the
gain, that is a genuinely useful result and must not be buried: it would
mean `candidate_genome.depth` belongs in the feature block and the
gradient-structure features do not.

---

## 9. Tests (pytest, CPU, must all pass; this is the build's test gate)

Create `code/test_ladder_ablation.py`.

1. **T1 cohort field regression.** Assert that filtering on
   `selection_context.source == "outcome_blind_audit"` yields **zero**
   rows on both real datasets, while filtering on
   `selection_context.selection_reason` yields > 0. This pins the exact
   mistake made during the audit.
2. **T2 cohort exclusion.** Assert no row whose higher-horizon
   `selection_reason` is `ranked_promotion` or `bottom_audit` enters the
   cohort.
3. **T3 forbidden feature.** Assert that no feature vector column is
   derived from `loss_improvement_per_mparam` / trainable param count —
   e.g. assert the feature-name list equals the exact expected set for
   each model.
4. **T4 no pooled headline.** Assert the reported verdict is computed
   from per-generation paired differences, not from a single pooled rho.
   (Construct a synthetic 2-generation fixture where the pooled rho and
   the paired-difference verdict DISAGREE, and assert the code follows
   the paired result.)
5. **T5 NaN guard.** Synthetic row with `optimizer_distance_summary.last
   == 0.0` → derived feature is NaN, row is dropped, drop is COUNTED in
   the census. Assert the value is never 0.0 and never imputed.
   **Additionally** assert the real-data NaN drop count is **0** on both
   datasets (§4): the guard is defensive and must be known not to fire
   here, otherwise it would be dead code proven only by its own fixture.
9. **T9 cohort helper equivalence.** Assert the single
   `is_unbiased_reason` exact-set helper (§3.1) returns the same verdict
   as the pre-existing substring predicate for EVERY distinct
   `selection_reason` value present in both real datasets, AND assert the
   distinct-value set is exactly `{initial_generation, ranked_promotion,
   outcome_blind_audit, bottom_audit, birth_random_audit}` — so a new
   reason string appearing later fails this test instead of silently
   changing the cohort.
10. **T10 horizon fence.** Assert every pair entering the analysis has
    `(N_low, N_high) == (50, 125)`; construct a fixture containing
    (125, 400) rows and assert they are excluded (§3.2).
11. **T11 generation census.** Assert the runtime pair-contributing
    generation count is derived by pairing, NOT hardcoded: on the real
    data assert scale_1 reports 12 generations present / 10 contributing
    with excluded ids `{6, 11}`, and scale_5 reports 3 present / 2
    contributing with excluded id `{2}`. Assert the excluded ids carry a
    stated reason ("no N125 rows"). This pins §3.4 and would have caught
    the first draft's wrong 10/2 claim.
6. **T6 read-only.** Assert the datasets' sha256 are unchanged after a
   full run.
7. **T7 registry untouched.** Assert `FEATURE_REGISTRY_ID` in
   `feature_registry.py` and the literal in `campaign_schema.py` are
   unchanged by the run and still equal each other.
8. **T8 low-N labelling.** Synthetic generation with n = 5 → output
   marks it `LOW_N`; scale_5 results are marked `DIRECTIONAL_ONLY`.

**Self-guarding requirement (R16 pattern, mandatory).** Every test that
depends on a chosen constant or fixture must ASSERT ITS OWN
PRECONDITIONS, so it fails loudly instead of passing vacuously. In
particular T4's fixture must assert that the pooled and paired verdicts
genuinely differ in the fixture — if they agree, the test proves nothing
and must error, not pass.

**Mutation evidence required.** For at least T1, T4, T5, T10 and T11:
break the implementation deliberately, show the specific test goes red,
restore. Report the evidence. A test that stays green under its own
mutation is not accepted.

**Revision note (2026-08-02).** This SPEC was revised after `spec-critic`
returned FAIL on the first draft. Fixed: wrong paths (C1), the
cohort-helper contradiction (C2), the wrong generation counts 10/2 vs the
real 12/3 with 10/2 *contributing* (H2), the unfenced adjacent-horizon
pairing (H3), the false "`xz_last` is 0.0 in some rows" claim (M1), the
self-contradictory rank-transform (M2), and the unpinned interval method
and ridge alpha (M3/M5). Three of those were factual errors by the
author, verified against the data before revising. The critic also
confirmed as correct: the promotion-composite formula, the registry pin,
T1's zero-`source` fact, and the CLAUDE.md lesson invoked in §8.

---

## 10. Out of scope (do not do these)

- Registry bump, backfill, enriched dataset files.
- The other 9 proposed features (already triaged out — see findings §2).
- `anchor_observation` as a target: it is tied to a specific base
  checkpoint and therefore not comparable across generations, which is
  the axis this measurement runs on. Noted as a future target only.
- N400 / N1000 horizons: the unbiased cohort there is 100 and 10 rows
  TOTAL at scale_1. Out of scope at this sample size.
- Any change under `evolutionai/`.

---
## TEST PLAN

Authored by the coordinator after the pipeline blocked at `test_audit`
(2 rounds, both FAIL). Rounds 1 and 2 raised 15 BLOCKING findings; the
implementer CLOSED all of them (see dossier §3b twice, gate GREEN, 22
tests). Round 3 then opened ~5 NEW findings — a moving bar the framework
fix now structurally prevents. This section bounds round 1 as well.

**Scope discipline.** The study's CONCLUSION IS ALREADY DECIDED AND
NEGATIVE: the two xz features are NOT adopted (they collapse across
scales, 0.86 -> 0.29), no registry bump, no backfill, no production
change. The measurement numbers were INDEPENDENTLY REPRODUCED by the
coordinator from scratch. Therefore this suite's job is to make the
measurement TOOL trustworthy for possible reuse — NOT to gate a
deliverable. Audit accordingly: proportionality is a requirement, not a
courtesy.

### A. Behavioural tests required, per acceptance criterion

| # | criterion (SPEC §) | behavioural test |
|---|---|---|
| 1 | §3 cohort field | filtering on `selection_context.source` yields 0 rows on BOTH real datasets; `selection_reason` yields > 0 |
| 2 | §3 cohort exclusion | no row whose higher-horizon reason is `ranked_promotion` / `bottom_audit` / `initial_generation` enters; asserted behaviourally, not by schema |
| 3 | §3.1 reason vocabulary | the distinct `selection_reason` set equals exactly the five known values; a new value fails the test |
| 4 | §3.2 horizon fence | every analysed pair is `(50, 125)`; a fixture containing (125,400) rows is excluded |
| 5 | §3.4 generation census | pair-contributing generations DERIVED by pairing; scale_1 reports 12 present / 10 contributing / excluded `{6,11}` with reason; scale_5 3 / 2 / `{2}` |
| 6 | §4 forbidden feature | model feature-name lists equal the exact expected sets; nothing derived from `loss_improvement_per_mparam` or a param-count denominator |
| 7 | §4 NaN guard | synthetic `xz_last == 0` / missing / negative -> NaN, row dropped, drop COUNTED; value never 0.0, never imputed; AND the real-data drop count is asserted to be 0 |
| 8 | §5 N50 provenance | features come from the N50 row only; fixture with DISTINCT N50/N125 feature values proves N125 values never leak into the feature vector |
| 9 | §6.1 paired verdict | verdict computed from per-generation paired differences; fixture where pooled and paired verdicts DISAGREE, code follows paired (fixture must assert they genuinely disagree) |
| 10 | §6.1 labelling | scale_5 emits `DIRECTIONAL_ONLY` in EVERY block including NaN-census sub-blocks; no `VERDICT_BEARING` anywhere under scale_5 |
| 11 | §6.2 transfer isolation | the cross-scale model is fitted on scale_1 rows ONLY; a mutation adding scale_5 rows to the fit must be caught |
| 12 | §8 kill-condition branches | all THREE branches exercised: positive-with-interval-excluding-zero, negative, and interval-including-zero -> `UNDECIDED` |
| 13 | §2.2 read-only | dataset sha256 unchanged after a full run; `--out` REFUSED if it aliases either input path |
| 14 | §2.3 registry untouched | `FEATURE_REGISTRY_ID` and the `campaign_schema` literal unchanged and still equal |

### B. Named mutations the suite MUST catch

Each must be applied to production code, shown to fail a
criterion-linked assertion, and reverted. **The evidence file must record
the CURRENT test count** — the previous evidence said "19 passed" while
the suite now has 22, which is why it was rejected as stale.

- M1 read `source` instead of `selection_reason` -> test 1
- M2 drop the horizon fence -> test 4
- M3 hardcode `n_generations = 10` -> test 5
- M4 add `loss_improvement_per_mparam` to model C -> test 6
- M5 impute 0.0 instead of NaN -> test 7
- M6 read N125 features into the feature vector -> test 8
- M7 compute a pooled rho instead of paired differences -> test 9
- M8 label scale_5 `VERDICT_BEARING` -> test 10
- M9 include scale_5 rows in the cross-scale fit -> test 11
- M10 accept an `--out` path aliasing an input -> test 13

### C. EXPLICITLY OUT OF AUDIT SCOPE

These were raised in earlier rounds. The coordinator has judged them out
of scope with reasons. Record them as RESIDUAL; do NOT block on them.

1. **`pyproject.toml:63` `testpaths = ["tests"]`.** VERIFIED TRUE, and it
   is a REPO-WIDE fact affecting EVERY experiment test suite in this
   project, including the unrelated 107-test Koşu A suite. Changing
   global pytest discovery is far outside this measurement's blast
   radius and would alter CI behaviour for the whole repository. Filed
   as a separate PARK item. **OUT.**
2. **Comprehensive stdout table-content assertions.** The JSON report is
   the artifact and IS asserted field-by-field. stdout is a convenience
   view; asserting section headings and labels is sufficient. **OUT.**
3. **Exact-set vs substring cohort filter discrimination beyond test 3.**
   The two are provably equivalent over the observed reason vocabulary;
   the correct guard is pinning the vocabulary (test 3), which fails the
   moment a new reason appears. Demanding a fixture where they diverge
   tests a state that cannot exist in the data. **OUT.**
4. **Model A/B behaviour on invalid optimizer-distance rows.** Real data
   contains ZERO such rows (verified: 0/7819 and 0/1850). Test 7's
   synthetic guard plus the real-count-is-zero assertion is the
   proportionate coverage. **OUT.**
5. **Pre-existing repo-wide `mypy` (81) and `ruff` findings.** Not
   introduced by this work. **OUT** — except any NEW finding in the files
   this work touched, which IS in scope.
6. **CPU-only / import-direction constraint tests.** The module performs
   no tensor work and `experiments/` importing `evolutionai/` is the
   permitted direction; a static assertion adds no signal. **OUT.**

### D. Audit exit condition

Round 1 verifies section A (14 tests) and section B (10 mutations, with
current test count recorded). Rounds 2+ verify ONLY closure of the
previous round's BLOCKING findings. Anything else is RESIDUAL. If
section A and section B are satisfied, the audit PASSES — irrespective
of further hardening ideas.
