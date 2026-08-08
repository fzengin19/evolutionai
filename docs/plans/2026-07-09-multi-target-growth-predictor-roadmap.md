# Multi-Target Growth Predictor and Scale-1 Data Factory Roadmap

## Status

Phase A and Phase B are implemented and CPU-verified. Scale-1 base preparation
is complete: the direct-tied 8,896,146-parameter base was manually stopped at
step 7,914 after 1,491,124,224 tokens. The frozen selected checkpoint is
`runs/base/scale_1/checkpoints/ckpt_step_0000007914.pt` (SHA-256
`0c5ae279244f14d15e8d467e3bd071495b290caef833f4f4c4fbe88a1230256a`),
byte-identical to `ckpt.pt`. The v2 N50 threshold calibration completed against
that checkpoint and its 17-candidate catalog; the qualified artifact is
`results/scale_1/threshold_calibration_v2_N50.json`. Its telemetry and the
base-anchor cache are SHA-256-bound to the selected base snapshot. Data collection
remains a manual operator action. Phase C (predictor dataset builder) still
requires explicit operator approval before it starts.

Phase B closed on CPU tests + the immutable legacy fixtures alone. It is an
infrastructure milestone, NOT empirical predictor validation: the scale-1 base
is trained and threshold-calibrated, but no data campaign or predictor fit has
run. The fixed anchor suite measures the base checkpoint's persisted fixed-val
stream; the anchor suite is 8 of the 40 persisted batches (a reliable fixed
comparison at a fraction of the per-candidate campaign cost of scoring all 40 at
every reached horizon). The base anchor cache was built on GPU for the selected
checkpoint (fingerprint `0b107fb77de2a7c46a065e88a5350a306ed6eab8bcd500d4a116af67e0d9f933`).
The loop-level anchor measurement runs on the GPU campaign path; the anchor
mechanism, fingerprint, atomic cache, and delta math are CPU-proven in
`accept_phase_b_observations.py`. True post-integration forgetting is deferred to
Phase F; Phase B measures probe-time anchor retention only, which never counts as
a forgetting label.

Current pause: start the resumable campaign in a 30-to-60-minute slice and inspect
throughput, disk growth, row validation, and the manifest before continuing. Do
not start Phase C or a larger campaign continuation until the operator explicitly
resumes it.

This is the central implementation plan for turning the scale-1 base into a cheap,
high-coverage growth-data factory and for selecting the first useful predictor.
It consolidates the older scale-transfer, autonomous-loop, and predictor notes
without changing the immutable 455-row scale-10 dataset.

Primary references:

- `PLAN_EVOLUTIONAI_REBUILD.md` sections 3.8 and 3.9
- `docs/plans/2026-07-07-scale-1-transfer-pilot.md`
- `docs/plans/2026-07-07-scale-profile-and-future-organ-roadmap.md`
- `experiments/growth_surrogate/2026-07-06-probe-discrimination/`

## 1. Binding Decisions

1. The existing 455-row scale-10 dataset and saturated checkpoint are immutable
   reference evidence. They are never rewritten or silently relabeled. They are
   read only through a read-only legacy adapter or fixtures; historical rows are
   never enriched in place, and any derived field lives in a separate join, never
   in the original row.
2. Scale 1 is a separate data factory. Its rows live under `results/scale_1/`
   and its checkpoints under `runs/base/scale_1/`.
3. One external predictor service may contain multiple target-specific models.
   The first implementation uses one tabular model per target because labels are
   sparse across probe horizons.
4. The predictor emits a vector of outcomes and uncertainties. It does not own
   the fitness policy. A separate decision function combines predicted quality,
   forgetting, stability, and measured cost.
5. Every future label must be captured during collection. Missing expensive
   labels remain null; they are never imputed as observed truth.
6. A feature is usable only if it existed at the decision stage being modeled.
   Availability is enforced by a typed registry and tested against leakage.
7. Scale-1 labels cannot influence scale-10 commit decisions until the transfer
   gate beats random selection with a predeclared confidence interval.
8. Exploration never disappears. Candidate generation keeps random and
   under-observed coverage even after a predictor becomes useful.
9. A predictor's rank or regression accuracy is evidence of association only.
   Predictive performance is never described or interpreted as causal evidence
   that a genome, telemetry, or trajectory feature drives a growth outcome.
10. A predictor is admissible only after it beats nuisance-only and loss-only
    baselines under the Section 6 comparison matrix and survives group-preserving
    permutation and candidate-label-shuffle nulls. Raw correlation or rank score
    alone never admits a predictor or authorizes autonomous steering.
11. Every newly trained base -- scale 1, the predictor-data-factory base, and every
    non-reference scale -- uses DIRECT tied embeddings (`factorized_emb_rank = 0`) so
    the factory matches the future production representation regime. Low-rank
    factorized embeddings are legacy compatibility only, ineligible for a new base;
    the `FactorizedEmbedding` rank>0 path is retained (read-only) for historical
    `ArchitectureRecord`s and checkpoints. The scale-10 / 57M reference stays rank 320,
    byte-identical.

## 2. Data Model

The append-only JSONL row remains the durable atomic unit. New rows carry a rich
schema block in addition to the existing raw probe telemetry.

### 2.1 Candidate genome

- architecture hash and mutation family
- ordered layer genes: position, attention, FFN, norm, cross connection
- FFN multiplier per layer
- depth, hyper-port sources, and gate type
- trainable island parameters and island/base parameter ratio
- generator seed and generator rule identifier

### 2.2 Base context

- scale and resolved architecture
- base snapshot identity and checkpoint hash
- base parameters, trained tokens, and step
- generation identity and parent snapshot
- base validation loss and recent saturation summaries when available
- corpus, tokenizer, precision, optimizer, and batch regime identities

### 2.3 Selection context

- source: random, under-observed, predictor-ranked, uncertainty-ranked, or
  outcome-blind audit
- typed selection reason and selection policy identifier
- source quota and candidate-pool size
- predictor bundle identifier when used
- predicted rank and uncertainty when used
- known selection probability or an explicit unavailable marker

### 2.4 Probe observation

- stage and probe horizon
- raw base, grown-loss, gradient, optimizer-distance, and gate trajectories
- exact dock-time loss
- shock, recovery, early/late slope, curvature, and gradient-health summaries
- measured time, memory, optimizer-state, parameter, and batch costs
- deterministic safety flags
- optional fixed-anchor losses and drift summaries

### 2.5 Labels

Labels are built by joining rows with the same candidate identity across horizons.
The original rows are not mutated when a later label becomes available.

### 2.6 Seed provenance

Each stochastic stage records its own seed as a distinct field, never a single
shared seed:

- generator seed
- base-training seed
- corpus-shuffle seed
- probe common-random-number (CRN) seed
- fold-assignment seed
- permutation-null seed
- bootstrap-resample seed

## 3. Feature Availability Stages

The registry defines the earliest legal use of every field:

1. `proposal`: genome and base context only
2. `after_n20`: proposal fields plus N20 telemetry
3. `after_n50`: proposal fields plus N20/N50 telemetry
4. `after_n200`: proposal fields plus telemetry through N200
5. `after_n400`: all probe telemetry
6. `post_integration`: long-horizon and forgetting outcomes

A model trained for `after_n20` must fail validation if any N50-or-later field is
present in its feature matrix.

## 4. Predictor Targets

The initial bundle predicts independent, non-redundant quantities.

### Quality regression

1. N50 loss improvement
2. N200 loss improvement
3. N400 loss improvement
4. N200 late loss slope
5. N400 late loss slope
6. long-horizon validation improvement

### Retention regression (probe-time, horizon-specific)

7. N50 mean fixed-anchor loss delta
8. N50 worst fixed-anchor loss delta
9. N200 mean fixed-anchor loss delta
10. N200 worst fixed-anchor loss delta
11. N400 mean fixed-anchor loss delta
12. N400 worst fixed-anchor loss delta

Targets 7-12 are probe-time retention observations, measured PER HORIZON on the
deterministic anchor suite: N50 retention is a feature at `after_n20` and a label
at `after_n50`, N200 retention spans `after_n50` to `after_n200`, and N400
retention spans `after_n200` to `after_n400`. They are not post-integration
forgetting and never populate a `post_integration` forgetting target; their group
is `retention`. True forgetting labels come only from the separately defined
long-horizon post-integration evaluation, deferred to Phase F. This makes the
initial bundle 19 targets (6 quality, 6 retention, 4 stability, 3 cost).

The N1000 quality label is an additive confirmation-track target, outside this
initial 19-target admission bundle. It uses the same typed registry but is not
eligible for fitting or steering until the separate N1000 confirmation protocol
(`docs/plans/2026-07-15-n1000-predictor-confirmation-protocol.md`) passes its
fresh-cohort and holdout requirements.

### Stability

13. maximum loss spike
14. recovery steps
15. dead-gradient probability
16. divergence or non-finite probability

### Cost estimates used before measurement

17. step time
18. peak reserved memory
19. optimizer-state bytes

Parameter count and any cost already measured at the decision stage are direct
fitness inputs, not prediction targets. Algebraic duplicates such as a raw value
and the same value divided by a constant are not separate targets.

## 5. Predictor Architecture

### 5.1 First predictor

Expose one predictor bundle with one model per target:

```text
PredictorBundle
  proposal models
  after-N20 models
  after-N50 models
  uncertainty estimates
  feature schema identity
  training-data fingerprint
```

Each model trains on every candidate that has its target label. This preserves the
N50 evidence that would be discarded by a dense multi-output target matrix.

Deeper-horizon models may consume out-of-fold predictions from shallower models.
They may never consume in-sample predictions because that would leak fitted labels.
Out-of-fold predictions must be generated under the same candidate-grouped (and,
where applied, blocked) folds used for evaluation, and a chained prediction is
classified as a derived loss/telemetry feature so the Section 6.2 ablation views
stay well-defined.

### 5.2 Model selection

Compare these baselines under identical grouped folds:

1. ridge baseline
2. independent XGBoost models
3. chained XGBoost models with out-of-fold shallow predictions
4. native shared-tree multi-output XGBoost on complete cases only

The native shared-tree model is a challenger, not the default. It must overcome
the data loss caused by complete-case training.

### 5.3 Neural transition

A masked multi-task neural predictor becomes eligible only when all conditions hold:

- at least 2,000 unique candidates
- at least 400 N200 labels
- at least 150 N400 labels
- at least 50 long-horizon or post-integration forgetting labels (probe-time anchor
  retention deltas do not count)
- at least two independent generations or scales for an out-of-distribution test

Its proposed structure is a shared genome encoder, a trajectory encoder, a base
context encoder, and masked target heads with learned task weighting. It replaces
the tabular bundle only after it clears the full Section 6.2 comparison matrix and
nulls and improves grouped held-out ranking and top-k lift over the tabular bundle.

## 6. Validation and Bias Control

Rows are grouped by candidate identity before splitting. Additional blocked tests
hold out generator seed, architecture families, generations, base snapshots, and
scales.

Primary metrics:

- Spearman and Kendall rank correlation
- actual top-decile recall
- top-k lift over random selection
- false-negative rate for genuinely strong candidates
- calibration or interval coverage
- cost-adjusted gain of the selected batch

Every promotion records why it happened. Random audit candidates continue to
receive deeper probes so labels are not restricted to prior predictor favorites.
The manifest records source quotas, pool size, and selection policy.

### 6.1 Falsification-first validation standard

A predictor's rank or regression score is evidence of association only. It is
never reported or interpreted as causal evidence that a genome, telemetry, or
trajectory feature drives a growth outcome. Feature importance is described as
"associated with," never "causes" or "drives." This standard is a reporting and
acceptance discipline, not a new abstraction: it is expressed through the existing
predictor evaluation, fold, and report code paths. Do not introduce a generic
RefutationPipeline class or a tests/refutation suite.

### 6.2 Mandatory comparison matrix

Every target is scored under identical grouped folds against a fixed set of
feature-set ablation baselines (distinct from the candidate model families
compared in Section 5.2) and label nulls:

- nuisance-only: base context, size, and cost features with no genome, loss, or
  telemetry signal
- loss-only: dock-time and base-loss trajectory features only
- genome-only: candidate genome features only
- telemetry-only: probe trajectory features only
- combined: all features admissible at the modeled stage
- grouped target permutation: within each held-out block (architecture family or
  generation) candidate labels are permuted across candidates while the block's
  label marginal is preserved, breaking the feature-label link without disturbing
  block-level base rates
- candidate-label shuffle: the row-level feature-to-candidate pairing is destroyed
  across the whole dataset, ignoring blocks; this removes candidate identity
  entirely and is a complementary coarse null, not a universally stricter one

Admission uses one predeclared primary metric per target (default: top-k lift over
random; rank correlation is secondary). The combined model is admissible only if
its primary metric exceeds BOTH the nuisance-only and loss-only baselines by a
predeclared minimum margin whose paired bootstrap confidence interval on the delta
excludes zero, AND it clears both nulls. Permutation and bootstrap use predeclared,
fixed resample counts (minimum 1,000 permutations and 2,000 bootstrap resamples).
Beating a raw-correlation threshold, or beating only the nulls, is necessary but
not sufficient. The group-preserving permutation is the primary statistically valid
null for blocked evaluation; the candidate-label shuffle is a complementary coarse
check. The gating target subset is pre-registered before evaluation, and admission
across targets applies a Benjamini-Hochberg false-discovery correction.

Ablation baselines are stage-conditional: at the `proposal` stage the loss-only and
telemetry-only views have no trajectory content and collapse to an intercept-only
baseline, so proposal-stage targets (including the cost estimates) are gated on
incremental value over nuisance-only alone; trajectory-stage targets use the full
matrix. Each target declares its applicable baselines.

### 6.3 Blocked evaluation and seed brittleness

Candidate-grouped folds remain the primary split. In addition, report blocked
hold-out evaluation by generator seed, base snapshot or generation, architecture
family, and scale. Three seeds are an initial brittleness check, never proof of
generalization; stable rank and top-k lift across the blocked splits, not seed
count, is the evidence standard. Report worst-group rank and lift, not only the
pooled average.

### 6.4 Deferred, held-out stress tests

Learning-rate, batch, and shuffle stress tests are not part of the admission
gate. They run only after a predictor passes its internal grouped held-out gate,
and only on a held-out confirmation set that played no role in model selection.

### 6.5 Confirmatory evaluation cohort

Predictor admission and top-k-versus-random claims are computed only on an untouched
evaluation cohort whose candidates all receive the target horizon independently of
predictor rank. Outcome-blind audit membership is selected before the deeper outcome
is observed. Training labels may stay sparse, but a confirmatory metric is never
computed only inside selected survivors: a cohort in which the deep label exists
only for predictor-preferred candidates is invalid for admission.

Cohort rows are held operationally untouched: they are excluded from model fitting,
feature selection, hyperparameter tuning, admission-margin tuning, and threshold
setting. The cohort is opened only for the one predeclared confirmatory evaluation.
The manifest records confirmatory membership and exclusion status alongside the
rank-independent labeling.

### 6.6 Predeclared primary admission task

The first primary admission task is predeclared: `after_n50` features predicting
`quality_n200_loss_improvement`, with top-k lift over random as the primary metric.
`quality_n400_loss_improvement` is confirmatory and secondary until its label count
is sufficient. Stability and forgetting targets act as vetoes wherever their labels
exist: a candidate that a stability or forgetting label marks as unsafe cannot be
admitted on quality rank alone.

## 7. Scale-1 Collection Campaign

### 7.1 Base preparation

1. Resolve scale 1 to the measured 8,896,146-parameter direct-tied architecture
   (`factorized_emb_rank = 0`; the former 5,566,098 rank-64 model is retired).
2. Train it in its isolated run directory.
3. Use a scale-aware token budget based on reference tokens per parameter, not the
   scale-10 absolute token cap.
4. Require a scale-1 safety-threshold calibration artifact before real collection.
5. Freeze and fingerprint the selected base checkpoint.

Preparation status: all five steps are complete. The selected checkpoint is the
status-section SHA-256-pinned step-7,914 snapshot. The qualified calibration is
v2 and refuses collection unless both its telemetry SHA-256 and its base checkpoint
SHA-256 still match. Calibration and collection use the separate, largest-candidate
VRAM-qualified CUDA probe batch of 128, not the base-training micro-batch of 736.

### 7.2 Candidate milestones

Collection grows in resumable generations:

| Milestone | Unique candidates | N200 labels | N400 labels | Purpose |
|---|---:|---:|---:|---|
| A | 500 | 100 | 38 | first tabular diagnostic |
| B | 1,000 | 200 | 75 | first deployable challenger |
| C | 2,000 | 400 | 150 | neural eligibility review |

All safe candidates receive N50. Approximately 20% receive N200 and 7.5% receive
N400. Promotion counts scale with generation size instead of staying fixed at
40 and 15.

At least 20% of every N200 and every N400 label budget is reserved for
outcome-blind random audit candidates. Audit membership is drawn before the deeper
target is observed and is recorded with a typed selection reason (`audit`) and a
known selection probability, so the confirmatory cohort of Section 6.5 is never
restricted to predictor favorites.

Milestone A is diagnostic-only. Its predictor is analyzed under the Section 6
falsification standard but never steers candidate generation or commit decisions,
and autonomous steering stays disabled through Milestone A regardless of measured
accuracy.

### 7.3 Candidate source mix

Before a useful scale-1 predictor exists:

```text
70% constrained random
30% under-observed families and combinations
0% predictor-ranked
```

After the predictor passes its held-out gate:

```text
60% predictor-ranked
30% constrained random
10% under-observed families and combinations
```

Deeper probing additionally reserves candidates selected for high uncertainty and
random audit. Predictor-ranked candidates never consume the entire deep-label budget.

### 7.4 Operator runtime gate

Scale-1 training and collection run resumably. After the first measured 30-to-60
minute slice, the operator reports throughput, projected completion time, disk
growth, and checkpoint retention before continuing the long campaign. The campaign
does not proceed past this slice without that report.

## 8. Scale Transfer Gate

The scale-1 predictor ranks an untouched scale-10 candidate pool. Actual scale-10
N50 and N200 probes compare:

- predictor top-k
- uncertainty/coverage batch
- random top-k

Scale transfer passes only when predictor top-k beats random AND the nuisance-only
and loss-only comparators at both horizons, with the paired bootstrap confidence
interval on each delta excluding zero. This mirrors the Section 6.2 admission gate
so a predictor cannot pass transfer on nuisance or size signal alone. Until then,
scale-1 data remains analysis-only and scale-specific models remain separate.

## 9. Implementation Phases

### Phase A: durable contracts and guards

- rich row schema and validation
- typed metric and availability registry
- fixed-horizon promotion policy
- calibrated-threshold requirement
- reference-asset resolver
- torn-row and immutable-reference tests

### Phase B: richer observations (implemented, CPU-verified)

- fixed anchor suite and before/after loss deltas
- extra gradient and optimizer summaries derived from already-recorded series
- exact selection context
- deterministic feature extraction from raw telemetry
- nuisance, selection, and fixed-anchor fields captured for every candidate so
  nuisance-only baselines, candidate-label-shuffle nulls, and worst-group
  forgetting analysis are reconstructable offline without re-probing
- full raw per-step trajectories retained so loss-only and telemetry-only
  ablations can be rebuilt from stored data alone

Fixed-anchor observation contract:

- one fingerprinted deterministic anchor batch plan per base snapshot
- base-snapshot anchor losses computed once and cached against that fingerprint
- the anchor suite is evaluated only at the predeclared checkpoints: the base
  snapshot once, then the grown candidate at N50 and each deeper reached horizon
- persist scalar per-anchor, per-checkpoint losses plus mean and worst deltas;
  never persist activation tensors
- ordinary CRN and gradient trajectories may remain per-step; the anchor suite is
  not evaluated per step

### Phase C: predictor dataset builder

- candidate-level joins across horizons
- stage-specific feature matrices
- target-specific label masks
- grouped fold assignments and data fingerprints
- nuisance-only, loss-only, genome-only, and telemetry-only feature views
  materialized beside the combined view so the comparison matrix is a data
  artifact, not an ad-hoc script
- group-preserving permutation and candidate-label-shuffle label sets emitted as
  reproducible fixtures

### Phase D: first tabular bundle

- pinned XGBoost dependency in the experiment environment
- ridge, independent, chained, and shared-tree comparisons
- uncertainty ensemble and report
- a structured refutation report per target: comparison-matrix scores,
  incremental value over nuisance-only and loss-only, group-preserving
  permutation-null distributions, top-k lift over random with bootstrap
  confidence intervals, and worst-group rank and lift across blocked splits
- no autonomous steering before the acceptance gate

### Phase E: scale-1 campaign

- manual base launch
- manual threshold calibration
- manual resumable data collection
- milestone reports at 500, 1,000, and 2,000 candidates

### Phase F: transfer and neural review

- scale-10 transfer experiment
- pool-or-separate decision
- masked multi-task neural challenger if label gates are satisfied

Phase dependency: the Phase B, C, and D infrastructure may close on CPU tests and
the immutable legacy fixtures alone, but no predictor is empirically admitted until
Phase E produces new scale-1 data and the Section 6 gates pass on it. A green
Phase B/C/D CI is an infrastructure milestone, not predictor validation.

Later growth-axis requirement: direct tied embeddings fix the representation regime
but do not by themselves make depth-only Lego growth sufficient at very large scales
(a fixed-width base cannot reach arbitrary capacity by stacking depth, and the
fixed-vocab embedding dominates a small base). A later phase must add a WIDTH-expansion
/ consolidation growth operator (grow or merge the model dimension and re-tie the
embedding). This roadmap records the requirement; it does not implement it here.

## 10. Phase Acceptance

No phase closes without:

- its contract and behavior tests
- power-loss and resume tests for persisted state
- leakage tests for every predictor stage
- byte identity of the 455-row reference dataset
- architecture and naming checks
- one clean QA pass after all discovered defects are fixed

These are CPU-CI invariants: they are automated and must be green before a phase
closes. They are distinct from the empirical research gates in Section 6. The
comparison matrix, incremental value over nuisance-only and loss-only, blocked
lift, permutation nulls, and worst-group reporting are manual operator research
gates evaluated on collected data; CPU CI never asserts them, and a green CI is
never reported as predictor validation. The 455-row scale-10 reference dataset
stays byte-identical throughout.

This plan authorizes infrastructure implementation only. Long GPU jobs remain
manual and must print their resolved scale, base fingerprint, thresholds artifact,
output paths, promotion counts, and candidate-source quotas before the first probe.
