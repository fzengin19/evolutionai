# Paired Growth Utility Predictor Protocol

## Primary Question

The first decision model predicts `utility_quality_delta`: the validation
advantage of a grown model over a continued-base control trained with the same
post-integration budget. Probe loss alone is not the primary target.

Only rows produced by the frozen scale-1 paired-outcome protocol may train this
target. Historical scale-1 rows, the scale-10 reference, gate-dose pilots, and
calibration runs remain useful diagnostics but are not interchangeable causal
labels.

## Join Contract

Each example must pass all of these checks:

- unique candidate and horizon observation;
- one frozen protocol ID and protocol hash;
- a validated frozen protocol manifest supplied explicitly to materialization;
- valid treatment/control pair manifest;
- exact SHA-256 match to the deepest source observation used by the outcome run;
- a deepest source observation at or beyond the frozen N400 minimum;
- stable candidate genome, base checkpoint, scale, architecture, generator seed,
  and schema across horizons;
- permanent causal split agreement, or deterministic derivation only when all
  observation rows consistently omit the stamp;
- confirmatory membership derived from every row for the candidate.

Retired horizons such as N20 are rejected. Pair lineage is checked field by
field: scale and base checkpoint also bind to the frozen protocol, while
architecture fingerprint, birth seed, and schema bind to the exact source
observation. Blanket equality between unrelated hashes is not used.
Pair identity fields are type-exact: JSON Booleans and numeric strings cannot be
coerced into birth seeds or schema versions.
Top-level outcome scale must match the frozen scale. Evaluator, compute budget,
integration location, identity map, optimizer configuration, and scheduler
configuration must remain identical across every completed pair pooled into one
dataset.

The protocol's split-manifest hash and train/calibration/holdout fractions must
match the active deterministic splitter before any row is processed.

Confirmatory candidates remain in the materialized audit record but carry
`fit_eligible=false`. Training and calibration code excludes them. Failed or
censored outcome statuses are counted in the artifact and never silently turned
into numeric labels.

A completed label must contain completed treatment and continued-base evidence
with the frozen step, batch, and evaluation budgets. The materializer recomputes
every per-batch control-minus-treatment delta and its mean; a claimed
`utility_quality_delta` is never trusted directly, and the recomputed value is
the only value written to the predictor artifact.

Every observation row must explicitly carry both confirmatory membership and
fit-exclusion flags as JSON Booleans, and both flags must agree within that row. Missing identity
fields are rejected rather than replaced by defaults. A birth seed of zero is a
valid explicit identity and must not be conflated with a missing field.

Holdout and confirmatory examples are written to separate immutable files. The
training artifact contains their paths, counts, and hashes but not their rows.
The trainer requires exactly those two sealed files and verifies hashes without
opening holdout contents. A per-output advisory process lock prevents concurrent
materializers from overwriting one another and releases automatically after
process death, even though the harmless lock file remains on disk.

The main training artifact is the commit marker for the two sealed files. If a
writer is interrupted before that marker exists, a retry removes only those
derived partial files and rebuilds all three. Append-only observation and outcome
sources are read once; provenance records the SHA-256 and byte length of the
exact parsed prefix, so a concurrent append cannot change the claimed snapshot.

## Model Sequence

The first executable challenger is a shallow, heavily regularized XGBoost
regressor. Categorical encoding, missing-value handling, and feature discovery
fit on the training split only. Calibration is used for model selection. The
holdout is not used by the trainer.

Every produced model remains `diagnostic_only`; this lane has no automatic
promotion path.

The XGBoost run is not admitted until there are at least 30 non-confirmatory
unique training candidates and five non-confirmatory unique calibration candidates.
Duplicate rows cannot satisfy either threshold. Early stopping predictions and
the saved booster both use exactly the winning tree range. The model, encoder,
report, dataset hash, frozen protocol identity, and per-file hashes are published
as one atomically promoted immutable directory. The dataset hash comes from the
same byte snapshot parsed for training; publication refuses if the source path
changes during fitting. Undefined rank correlation is encoded as JSON `null`,
never a non-standard NaN literal. With the complete
current 93-candidate paired campaign, the expected usable counts are 30 training,
6 calibration, 11 holdout, plus 46 isolated confirmatory candidates.

Separate early-horizon diagnostics may predict N125 and N400 probe outcomes from
earlier feature views. Their predictions may enter the causal model only as
out-of-fold features; raw in-sample auxiliary predictions are forbidden.
