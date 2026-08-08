# Scale-1 Causal Growth-Predictor Data Contract

## Status

The probe campaign and its N3000 continuation are complete for the current
review point: 1,510 canonical probe rows, 93 distinct candidates at N400 or
deeper, six N1000 rows, and three N3000 rows. The paired outcome GPU pilot has
completed two of the 93 eligible candidates; both records and both 1,000-step
treatment checkpoints are valid, leaving 91 candidates. Its active immutable
manifest is
`results/scale_1/probe_campaign_20260717/paired_outcomes/protocol.json` and is
bound to the Scale-1 checkpoint SHA, fixed validation stream, permanent split
rule, corrected matched-control policy, and paired outcome runner.

Implemented and tested: deterministic resumable checkpoint round-trip,
N1000-to-N3000 continuation plumbing, outcome-blind continuation sampling,
immutable treatment/control identity, fixed-validation post-integration
outcomes, atomic records, and fail-closed protocol validation.

The purpose of this contract is to prevent the probe runner, historical rows,
or a storage quota from silently becoming the scientific target.

## Research Question

The predictor must estimate whether integrating a candidate growth operation
improves the model relative to continuing the unchanged base for the same
training window. Probe telemetry is input only. It is not the final label.

The primary outcome is the paired post-integration validation-quality delta:

`utility_quality_delta = control_validation_quality - treatment_validation_quality`

Positive values mean that growth helped. The outcome is accompanied by separate
retention/forgetting, stability/safety, and compute-cost fields. No arbitrary
weighted composite is used as the training target or as the sole admission
rule.

## Observation And Outcome Stages

Every eligible candidate has the following observation contract:

1. `N50`, `N125`, `N400`, and `N1000` are probe observations.
2. `N3000` is a continuation observation for a pre-registered, outcome-blind
   sample of safe `N1000` candidates. It is not universal and is not itself the
   final label.
3. `POST_INTEGRATION` is the treatment/control outcome stage. It is measured
   only after the candidate is integrated into the real model and the matched
   no-growth control is run.

The input feature view for each prediction may contain only telemetry available
at or before that view's observation stage. Generation number, queue position,
selection decision, checkpoint path, and later outcomes are audit metadata and
are forbidden predictor features.

## Sampling Contract

- Collection is open-ended and manually stopped at a declared review point. A
  per-wave candidate count is an operational batch size, never an evidence
  target.
- Every candidate receives the `N50` safety/telemetry observation.
- Any finite, safety-passing candidate has positive inclusion probability for
  deeper stages.
- `N3000` membership is selected from frozen `N1000` fields before any
  post-integration outcome is visible. The selection manifest records the
  stratum and inclusion probability.
- The continuation sample must cover, with positive probability, the best
  finite candidates, random candidates, the worst finite candidates, and the
  finite failure tail. These are disjoint protocol strata; empty strata do not
  silently disappear and their empty status is recorded.
- NaN, Inf, construct failure, dead-island, or hard divergence is an immediate
  safety veto. The terminal telemetry and censor reason are retained; no final
  utility is imputed for that row.
- A poor but finite candidate is not a safety failure. It remains eligible for
  the pre-registered failure-tail sample.

## Matched Control Contract

Each treatment row must have an independently replayable control row. The pair
must share:

- the same base checkpoint hash and architecture;
- the same candidate birth block, data stream/order, evaluator, and compute
  budget;
- a frozen integration location and identity map;
- a frozen optimizer/scheduler configuration and seed policy;
- a protocol/schema hash.

Control failure is an explicit status, not a dropped row. The protocol must
define its retry policy before collection. Treatment/control pairs that cannot
be evaluated remain a separately reported conditional estimand; they are never
silently removed or imputed.

For this contract the control mode is explicitly `continued_base`: both arms
load a fresh copy of the exact base checkpoint, consume the same 1,000 training
batches at batch size 128, and use the same checkpoint-owned fixed validation
batches. The treatment updates only the new growth island; the control resumes
the unchanged full-base optimizer. This removes the extra-training confound:
the outcome measures growth against spending the same token/update window on
the existing model. Both role-specific optimizer policies are recorded in the
pair manifest.

## Resumable Checkpoint Contract

Before continuation sampling, every eligible candidate reaching `N1000` must be
written to a compact, atomically committed checkpoint containing:

- base checkpoint SHA-256;
- candidate island parameters and rewire/tie map;
- optimizer and scheduler state;
- exact step and sampler cursor/order;
- CPU/CUDA RNG states and precision/scaler state;
- model, data, code, protocol, and schema hashes;
- an integrity hash over the complete payload.

The order is mandatory: checkpoint all eligible candidates, atomically write
the frozen continuation manifest, then prune unselected checkpoint payloads.
Legacy weight-only files are insufficient for exact continuation. The current
format-1 N1000 files contain optimizer and loop/process RNG state; a stateless
MemmapCorpus correctly records `sampler_state=null` because its batch order is
fully determined by the saved loop RNG.

## Immutable Data Record

Every row and manifest must identify:

- scale and scale path;
- base/candidate/control lineage and all seed roles;
- observation stage and terminal status;
- every measured telemetry block, including gradients, loss trajectory,
  retention anchors, stability, and cost;
- selection reason, stratum, inclusion probability, and permanent split;
- checkpoint/protocol/schema hashes;
- treatment/control outcome and censoring reason when available.

Old datasets remain read-only archive material. They are not pooled with this
contract, used to tune new thresholds, or used to define new strata.

## Safety And Operations

The existing qualified Scale-1 threshold artifact remains the only source for
the current N50 safety values and must be hash-bound to base checkpoint
`ckpt_step_0000007914.pt` (`0c5ae279244f14d15e8d467e3bd071495b290caef833f4f4c4fbe88a1230256a`).
The artifact values are recorded in the launch manifest, not re-tuned from the
new campaign.

Operational limits (GPU memory, disk, wall time, and live checkpoint capacity)
may pause collection. They may not declare the evidence sufficient. A capacity
breach pauses at a completed atomic record and resumes later; it never drops a
candidate silently.

Holdout access is sealed. Stopping decisions may use coverage, safety, and
resource state, but not repeated inspection of held-out utility labels. Every
review, stop, retry, and intervention is logged.

## Scale Separation

Scale-1 is the primary estimand and first complete campaign. Approximately
10M, alternative learning-rate, and 57M/scale-10 campaigns are separate
provenance families with separate datasets, normalizers, manifests, and
protocol hashes. They are transfer-validation campaigns, never rows mixed into
the Scale-1 fit population.

## Frozen Launch Values

The launch manifest records the values below. Any change creates a new protocol
and a new output directory; it may not mutate rows from this campaign.

1. Post-integration window: 1,000 treatment steps and 1,000 continued-base
   control steps, both at batch size 128.
2. `N3000` continuation fraction: 50%, split equally across finite-tail,
   top-finite, bottom-finite, and random-finite strata.
3. Control: one attempt, `continued_base`; a failed control is recorded as
   `control_failed_censored` and is never imputed.
4. Storage guard: 512 GiB; per-candidate checkpoint guard: 2 GiB; overflow
   pauses at an atomic record.
5. Primary outcome field: `utility_quality_delta`, with separate bootstrap CI,
   permutation p-value, retention, stability, and cost fields. The minimum CI
   gate is 0.0 and is not a training target.
6. Review cadence: every 100 completed pairs. Candidate splits are a frozen
   SHA-256 identity rule: 70% train, 15% calibration, 15% holdout.

## Implementation Order

1. Publish and validate the frozen protocol hash. **Done.**
2. Implement and test compact checkpoint round-trip and exact continuation.
   **Done.**
3. Implement the real post-integration treatment/control runner. **Done.**
4. Implement outcome-blind continuation sampling, manifests, backpressure, and
   immutable splits. **Done.**
5. Run CPU/synthetic acceptance tests. **Done.** A small Scale-1 GPU pilot is
   still a user-triggered operational step.
6. Run the paired outcome lane for every current candidate that reached N400 or
   deeper, preferring the deepest available source row per candidate. The first
   review population contains 93 candidates.
7. Fit the predictor from paired post-integration labels; only then run scale
   transfer validation.

## Isolated Probe Launch Lane

The probe/telemetry lane may be collected in a new directory without touching
the historical `results/scale_1/dataset.jsonl`. It uses the canonical
`N50 -> N125 -> N400 -> N1000` ladder, disables the historical rescue budget,
and writes one manifest per generation. The command is deliberately separate
from the final causal launch: it produces resumable N1000 checkpoints and
continuation-ready observations, but it does not invent post-integration
treatment/control labels.

```text
--out-name scale_1/probe_campaign_20260717/dataset.jsonl
--manifest-name scale_1/probe_campaign_20260717/manifest_gen{generation}.json
--disable-rescue
--auto --execute
```

The real runner also refuses an unqualified or base-mismatched threshold
artifact and refuses to start if the fixed anchor suite is unavailable.

After the probe lane has produced its deep-observation cohort, the paired
outcome lane is started separately. It appends only to its own file and resumes
by candidate identity. The first launch writes one record as a GPU pilot:

```text
python experiments/growth_surrogate/2026-07-06-probe-discrimination/code/post_integration_runner.py \
  --input-dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/probe_campaign_20260717/dataset.jsonl \
  --input-dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/probe_campaign_20260717/n3000_dataset.jsonl \
  --output-dataset experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/probe_campaign_20260717/paired_outcomes/dataset.jsonl \
  --protocol experiments/growth_surrogate/2026-07-06-probe-discrimination/results/scale_1/probe_campaign_20260717/paired_outcomes/protocol.json \
  --base-checkpoint runs/base/scale_1/checkpoints/ckpt_step_0000007914.pt \
  --scale 1 --device cuda --max-new-records 1 --execute
```

After inspecting that single record and its GPU cost, rerun the same command
without `--max-new-records 1`; existing candidate identities are skipped and
the remaining 92 records continue into the same dataset.
