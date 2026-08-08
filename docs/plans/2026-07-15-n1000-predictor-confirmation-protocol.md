# N1000 Predictor Confirmation Protocol

## Status

This is an experiment-specific confirmation protocol. It does not silently
replace the primary admission task in the multi-target roadmap. No production
gate change, predictor steering, or GPU campaign is authorized by this document
alone.

The typed `quality_n1000_loss_improvement` target has now been added to the
campaign registry and its acceptance contract. The fresh-cohort runner is also
ready in `gate_dose_pilot.py`; the GPU run itself is still pending.

The gate-dose extension is complete and is recorded in
`experiments/growth_surrogate/2026-07-06-probe-discrimination/gate_dose_pilot_findings.md`.

## Evidence snapshot

- Scale-1 base: direct-tied, 8,896,146 parameters.
- Parent gate-dose pilot: 12 candidates, N50 and N400.
- Extension: the same 12 candidates, three gate policies, N1000, 36/36 cells.
- Extension safety failures: zero; the main dataset was not mutated.
- N1000 final-window median improvements: current `+0.0010854`, gate 0.10
  `+0.0010246`, gate 0.20 `+0.0011935`.
- Gate 0.20 wins 7/12 paired candidates, with median difference only
  `+0.0000575`; this is not enough evidence to change production.
- With an explicit `N==400` filter, N400-to-N1000 rank rho is 0.839 for
  current, 0.811 for gate 0.10, and 0.727 for gate 0.20.
- The live scale-1 dataset has 2,603 rows but only nine N1000 rows (three fit
  rows and six confirmatory rows). It is not large enough for a trustworthy
  N1000 predictor fit.

## Predictor contract

### Primary target

The long-horizon target for this confirmation track is:

`quality_n1000_loss_improvement = features.loss_drop_vs_base_last_window`

The target is measured at N1000, uses the predeclared final-window loss
improvement against the frozen base, and is higher-is-better. Attached loss,
single-step shock, and raw per-step series are not substitutes for this label.

The target must be added to the typed target registry and acceptance tests before
any fitter consumes it. Until that code change is approved and tested, N1000
rows remain analysis-only.

### Legal feature stages

- `after_n50`: proposal/genome/base fields plus N50 scalar summaries.
- `after_n400`: proposal fields plus N50/N125/N400 scalar summaries.
- N1000 telemetry, N1000 anchor outcomes, selection outcomes, candidate ids,
  hashes, seeds, and post-label fields are forbidden as inputs to the N1000
  predictor.

The main candidate model should use `after_n400` features for the first
long-horizon confirmation because N400 has a measurable association with N1000.
An `after_n50` to N1000 model is a secondary early-warning analysis, not the
primary admission task.

### Safety and retention

Quality is never the only decision signal. Divergence, non-finite values,
dead-gradient, and anchor-retention vetoes remain separate labels. A quality
rank cannot admit a candidate that fails a declared safety veto.

## Data partition and leakage rules

1. The seed-17 N1000 extension is a **diagnostic internal holdout**, not an
   unbiased external validation set. Its candidates were selected in the parent
   pilot, so survivor bias is possible.
2. Do not append the 36 extension rows to the ordinary fitting matrix. Keep
   their candidate ids, policy ids, checkpoint hash, and file hashes immutable.
3. The three policies are repeated arms over the same candidate identities, not
   36 independent candidates. Any comparison must group by candidate id.
4. A future confirmatory cohort is selected before N400/N1000 outcomes are
   observed. Its membership is excluded from fitting, feature selection,
   hyperparameter tuning, threshold selection, and admission-margin tuning.
5. Candidate identity is the split unit. No candidate may occur in both train and
   evaluation. Generator seed and base snapshot are additional blocked folds.
6. The policy and gate value are explicit experiment metadata. They are not
   allowed to masquerade as genome features or leak a post-outcome decision.

## Admission test

The first implementation compares, under identical grouped folds:

- nuisance-only baseline;
- loss-only baseline;
- genome-only baseline;
- N400 telemetry-only baseline;
- combined model;
- group-preserving label permutation and candidate-label-shuffle nulls.

Primary metric: top-k lift over random selection. Secondary metrics: Spearman,
Kendall, top-k recall, false-negative rate, and interval coverage. The combined
model is admissible only if its predeclared primary metric beats both nuisance-only
and loss-only baselines with a paired bootstrap interval excluding zero and clears
both null checks. Raw correlation alone is not admission evidence.

## Minimum fresh validation

Before changing the gate or allowing predictor steering:

- use a new generator seed and a fresh candidate cohort independent of seed 17;
- select candidates outcome-blind, with random and under-observed coverage;
- use at least 24 candidates, with 32 recommended for the first replication;
- predeclare the current gate policy, feature stage, N1000 target, folds, and
  primary metric before the run;
- provide the N1000 label for the confirmatory candidates independently of rank;
- store separate generator, base, corpus, CRN, fold, permutation, and bootstrap
  seeds plus checkpoint/data SHA-256 values.

The first fresh replication should keep the current gate policy only. Repeating
all three gate policies is a separate gate-policy experiment and is not needed
to train the first production predictor.

## Ordered next steps

1. [done] Add `quality_n1000_loss_improvement` to the target registry and update
   its leakage/registry acceptance tests.
2. [done] Add the isolated fresh-cohort runner. It accepts only N1000, a new
   outcome-blind seed, and the `current` policy, and writes a separate manifest.
3. Build a read-only N1000 analysis view that keeps the extension quarantined and
   reports candidate-grouped folds, baseline comparisons, nulls, and confidence
   intervals.
4. Freeze the predictor specification and cohort manifest before a new GPU run.
5. Run one fresh current-policy cohort to N1000; inspect integrity and coverage
   before any larger campaign.
6. Fit the first predictor only after the fresh cohort and the existing scale-1
   labels are joined under the rules above. Keep all steering disabled until the
   admission matrix passes.
