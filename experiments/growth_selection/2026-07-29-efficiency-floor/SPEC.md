# BUILD SPEC -- efficiency-floor replay study

## REVISION 1 -- resolutions for the spec-critic (C1, C2, H1-H4, M1-M6)

These override anything below that conflicts with them.

**C1 -- the health gate consumes RECORDED VERDICTS, not thresholds.** The
original text told you to read numeric thresholds out of `recovery.*` /
`broken.*`. Those fields store the *result* of the comparison, not the
threshold, so the instruction was unsatisfiable. The gate drops a candidate
if ANY of these is true:

    broken.identity_fail  or  features.identity_pass is False
    broken.dead_gradient
    broken.loss_spike
    recovery.island_alive_ok is False
    recovery.excess_ok is False

The gate performs **no comparison of a raw feature against a constant**.
Accept-test 2 is replaced accordingly (see below).

**C2 -- `composite_scores` and `drop_of` are BANNED from the decision
path.** Both impute: `composite_scores` does `feat(...) or 0.0`, and
`drop_of` silently falls back to a different drop window. That violates
"censor, never impute". Therefore:

- Floor, ranking and every reported decision number read fields through
  `feat()` directly (it returns `None` correctly) and **censor** the row
  with a recorded reason and count when a needed field is `None`.
- `composite_scores` / `drop_of` may be called ONLY to produce clearly
  labelled descriptive tables, never a decision number.
- The mandated drop field is exactly `features.loss_drop_vs_base_last_window`.
  No fallback to `loss_drop_vs_base_last`.

Rule 7 below still holds for non-imputing helpers (`feat`, `load_rows`).

**H1 -- bootstrap unit and statistic.** Resampling unit is the
**candidate** (with replacement, within the (scale, rung) audit
population). Per resample: rebuild every τ arm's selected set from the
resampled pool, compute that arm's set-level median N400 drop, and take
`metric(τ) - metric(τ=0)` **on the same resample**. That difference vector
is what goes into `paired_bootstrap_ci`. 2000 resamples, seed recorded.

**H2 -- cohort-count query.** Count = number of ROWS satisfying
`N == rung AND selection_context.selection_reason == cohort`, **pooled
across generations, per scale**. Assert against the table below on that
query exactly. Analysis is still per-generation; only the assertion is
pooled.

**H3 -- recall@K and false-cull populations.**
- Population for both = audit-cohort candidates **that actually have a
  measured outcome at the rung in question**. Candidates without one are
  excluded and counted, never imputed.
- `K = min(10, floor(population_n / 2))`. Report the K actually used in
  every cell. If `population_n < 10`, flag the cell.
- recall@K = fraction of the true top-K (by measured N400 drop, within that
  population) that cleared the floor.
- false-cull denominator = culled candidates **that have an N400
  measurement**; "top quartile" is the 75th percentile of that same
  population's measured N400 drop.

**H4 -- gain multiplier.** Median of **per-candidate ratios**
`drop_N125 / drop_N50`, over candidates whose `candidate_id` appears at
both rungs with both fields non-null. Depth field is
`candidate_genome.depth` (values 1-4). Report per scale separately;
scale_5's published numbers (d1 16.9x, d2 9.3x, d3 7.1x, d4 5.4x) are a
cross-check, not an input.

**M1 -- required n.** From the bootstrap: report the sd of the paired
difference and the n needed for 80% power at alpha 0.05 against the
*observed* effect size (`n = (1.96+0.84)^2 * sd^2 / effect^2`). When the CI
covers zero, report that n as the study's answer instead of a winner.

**M2 -- FLOP denominator trigger.** Use it only when
`cost.flops_per_token` is non-null. It is null throughout the in-sample
data, so the expected outcome is a recorded skip with the null count. Do
not substitute `train_flops` (that field belongs to the lego_docking pilot,
not this dataset) and do not derive FLOPs yourself.

**M4 -- percentile mechanics.** Linear-interpolated percentile over the
surviving pool's efficiency values; a candidate survives when
`efficiency >= P_tau` (ties at the boundary are KEPT). τ=0 must remove
nobody.

**M5 -- K.** Fixed by H3's formula. Do not read K from any manifest.

**M6 -- input integrity.** Hash and length the raw file bytes yourself
(`Path.read_bytes()`), independently of `load_rows`, and assert
`load_rows` reported **zero** torn lines. Record both in the output.

**L2 -- one result file per scale**, and the overwrite refusal is
per-scale-file.

Repo: `/home/cachyos/projects/evolutionai`. Python: `~/.venvs/evolutionai-mamba/bin/python`.
Pre-registration you must implement literally:
`experiments/growth_selection/2026-07-29-efficiency-floor/protocol.md`.
Read it first. It is frozen; do not redesign it to make coding easier.

This is a **read-only replay** of data already on disk. No training, no GPU,
no engine changes. It should run in seconds to minutes.

## Hard rules (violating any of these fails the build)

1. **Never modify anything under `evolutionai/` or `scripts/`.**
2. `experiments/` may import `evolutionai/`; never the reverse.
3. **Do not modify the campaign datasets.** Open them read-only. Assert the
   byte length and sha256 of every input you read and record both in the
   output, so a later reader can prove which bytes produced which number.
4. **Never overwrite a non-empty result file.** Filename must contain the
   scale and the number of thresholds tested.
5. No version-suffix names (`_v2`, `_new`). No `inline` prefix.
6. All new code under
   `experiments/growth_selection/2026-07-29-efficiency-floor/code/`.
7. **Do NOT reimplement analysis that already exists.** Import from
   `experiments/growth_surrogate/2026-07-06-probe-discrimination/code/analyze_dataset.py`:
   `composite_scores`, `feat`, and its row-loading helpers. Add missing
   statistics *to that module* only if they are genuinely general; otherwise
   keep them local. Writing a second copy of an existing computation is a
   build failure.
8. Censor, never impute. A row missing a needed field is excluded with a
   recorded reason and a count, never defaulted to 0.

## Inputs (verify these exist before starting)

- `experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/dataset.jsonl` (7819 rows)
- `experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_5/dataset.jsonl` (1850 rows)

Rows carry `N` (50/125/400/1000), `candidate_id`, `generation_id`,
`selection_context.selection_reason`, `features.*`, `candidate_genome.*`,
`cost.*`. A candidate appears once per rung it reached; join on
`candidate_id`.

**Scales are: scale_1 = ~9M params (dim 192, 7 layers), scale_5 = ~28.7M
(dim 320, 13 layers).** There is no "33M" model; do not invent one.

## What to build

### `code/replay.py`

For each scale and each generation independently:

1. Build the N50 pool (all candidates with a completed N50 probe).
2. **Health gate** (hard): drop candidates failing `identity_pass`, or with
   `dead_gradient`, or `island_grad_alive_ratio` below the campaign's own
   recovery criterion, or `max_loss_spike` above it. Read the thresholds
   from the row's own `recovery.*` / `broken.*` fields -- do NOT invent
   constants.
3. **Efficiency floor** at percentile τ ∈ {0, 10, 25, 50, 75, 90} of the
   *surviving pool's own* distribution (self-normalising; τ=0 = no floor =
   the control arm). Three denominators, each run separately:
   `loss_improvement_per_mparam`, `loss_improvement_per_second`, and a
   FLOP-based one if the row supports it (if not, record why and skip it --
   do not fabricate a FLOP count).
4. **Rank** survivors by `loss_drop_vs_base_last_window` and take top-K.
   Use the campaign's own promotion quota for K if the manifest records it;
   otherwise K=10 and say so.
5. Look up each selected candidate's **actually measured** N125 and N400
   outcome.

### Evaluation set -- this is the part that makes or breaks the study

Score **only** on candidates whose promotion was independent of the rule
being tested: `selection_context.selection_reason` in
{`outcome_blind_audit`, `bottom_audit`, `birth_random_audit`}.
`ranked_promotion` rows are contaminated (they were promoted *by* the rule
under test) and may appear in descriptive tables only, clearly labelled,
never in a decision number. Verified counts:

| cohort | s1 N125 | s1 N400 | s5 N125 | s5 N400 |
|---|---|---|---|---|
| outcome_blind_audit | 500 | 100 | 100 | 20 |
| bottom_audit | 300 | 100 | 60 | 20 |
| birth_random_audit | 46 | 70 | 9 | 15 |

Assert these counts at load time. If they do not match, stop and report --
do not proceed against different data than the protocol was written for.

### Metrics per (scale, generation, τ, denominator)

- realized N125 / N400 drop of the selected set (median and mean)
- **recall@K**: fraction of the true top-K-at-N400 that cleared the floor
- **false-cull rate**: of candidates the floor removed, the fraction that
  landed in the top quartile at N400 -- this is the floor's real risk
- mean trainable parameter cost of the selected set
- n and censored-count for every cell

Uncertainty: paired bootstrap over candidates via
`experiments/ab_harness/statistics.paired_bootstrap_ci`. τ values are
compared **paired on the same pool** (CRN logic), never as independent
samples.

### `code/gain_multiplier.py`

Re-measure the gain multiplier (`drop_N125 / drop_N50`, median) per lego
depth, **separately for scale_1 and scale_5**. Protocol constraint 3 says
the scale_5 numbers (d1 16.9x, d2 9.3x, d3 7.1x, d4 5.4x) must not be
assumed to hold at scale_1. Then test whether rescaling the N50 drop by the
measured multiplier before ranking improves the selected set -- report it as
an alternative to the floor, not a replacement, unless the numbers say
otherwise.

### `code/accept_replay.py`

The build's test command. Must exit non-zero on any failure. Assert:

1. Input datasets load, and the audit-cohort counts match the table above.
2. The health gate consumes only recorded verdict booleans (REVISION 1/C1):
   assert the gate function references `broken.identity_fail`,
   `broken.dead_gradient`, `broken.loss_spike`, `recovery.island_alive_ok`,
   `recovery.excess_ok` (or `features.identity_pass`) and performs no
   comparison of `island_grad_alive_ratio` or `max_loss_spike` against any
   constant. Also assert `composite_scores` and `drop_of` are NOT reachable
   from the decision path (REVISION 1/C2) -- e.g. by asserting the decision
   functions do not call them.
3. τ=0 reproduces the pool exactly (no candidate removed) -- the control arm
   must be a genuine no-op.
4. The floor is computed from the surviving pool's own distribution: shifting
   every efficiency value by a constant must not change which candidates
   survive (scale-invariance smoke test on synthetic input).
5. **No decision metric is computed from `ranked_promotion` rows.** Assert
   the evaluation set contains none.
6. Results file refuses to overwrite when it already exists.
7. Every reported cell carries its `n` and censored count; no cell reports a
   statistic with n < 5 without flagging it.
8. `git diff --name-only` touches nothing outside
   `experiments/growth_selection/2026-07-29-efficiency-floor/`.

## Test command for `ai build`

```
~/.venvs/evolutionai-mamba/bin/python experiments/growth_selection/2026-07-29-efficiency-floor/code/accept_replay.py
```

## Deliverable

`results/floor_replay_<scale>_6tau.json` plus a `findings.md` that answers,
per the protocol's pre-registered decision rule: which τ (if any) beats
τ=0, and whether the unbiased-cohort n is large enough to say so. If it is
not, say so and report the required n. **Do not declare a winner on an
underpowered comparison.**
