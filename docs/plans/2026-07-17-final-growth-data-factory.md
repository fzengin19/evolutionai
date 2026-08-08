# Final Growth-Predictor Data Factory

## Status

This document records the earlier probe-factory implementation. It is
**superseded as the launch contract** by
`docs/plans/2026-07-17-scale1-causal-data-contract-v1.md`.

The probe implementation and CPU acceptance remain useful, but no GPU campaign
may start from this document alone. The causal contract adds the matched
post-integration control, exact resumable continuation, frozen splits, and
operational/admission parameters that are still missing here. Historical
datasets and manifests remain byte-preserved.

## Canonical Collection Contract

- Probe ladder: `N50 -> N125 -> N400 -> N1000` at every scale.
- `N20` and `N200` are historical names, not active promotion tiers.
- Per 500-candidate generation, the intended rows are `N50=500`,
  `N125=200`, `N400=40`, and `N1000=3`. Attempted, completed, rejected, and
  additive audit counts are recorded separately in the manifest.
- The birth-random audit (`BIRTH_AUDIT_K=8`) is selected before any outcome and
  is followed through N400. Its rows are not silently dropped.
- The historical quarantine-rescue lane is excluded from the final factory
  budget. Use `--disable-rescue`; historical rescue rows remain analysis-only.
- Auto mode resumes only an incomplete generation; a complete generation is
  left byte-identical and collection advances to the next generation.

## Predictor Targets

The first predictor has four separate tasks, not one scalar score:

| Task | Earliest legal features | Label |
|---|---|---|
| `quality_n400_loss_improvement` | `AFTER_N50` | `AFTER_N400` |
| `retention_n400_anchor_mean_loss_delta` | `AFTER_N125` | `AFTER_N400` |
| `stability_n50_max_loss_spike` | `PROPOSAL` | `AFTER_N50` |
| `cost_n50_step_time` | `PROPOSAL` | `AFTER_N50` |

The complete 20-target registry is retained for diagnostics. Safety and
retention vetoes remain separate from any quality ranking; a composite utility
is reporting-only and cannot admit a growth candidate.

## Scale Separation

- `scale_1` (8,896,146 direct-tied parameters) is the initial fit/data lane.
- A non-anchor approximately-10M run gets its own scale path and provenance.
- The historical scale-10/57M rank-320 model is transfer validation only. Its
  rows are never mixed into the scale-1 fit population.
- Learning-rate and geometry variants are separate campaigns, never nuisance
  columns hidden inside one population.

## Read-Only Audit Result

The current canonical scale-1 dataset has 2,603 valid rows:

- horizons: `N50=1841`, `N125=613`, `N400=140`, `N1000=9`;
- generations 0--2 are complete; generation 3 currently has only 341 N50
  rows and no manifest, so it must resume before the corpus is considered
  complete;
- 2,387 fit-eligible rows and 216 outcome-blind external-audit rows;
- zero malformed or schema-invalid rows;
- three manifests have matching row counts and the correct typed ladder;
- the old scale metadata in those historical manifests is reported but not
  rewritten;
- all rows share one base/corpus/code provenance family.

There are therefore two separate blockers: the incomplete generation-3 ledger,
and the fact that all completed rows share one base/corpus/code provenance
family. The data is structurally usable, but a family-held-out generalization
claim cannot be made from one base family. More scale-1 collection may
continue, but predictor admission stays blocked until generation 3 is closed
and a second independently seeded base/corpus family (or a declared
cross-scale transfer validation) exists.

The isolated seed-18 N1000 pilot is correctly classified as external audit only:
32 rows, zero schema-v7 rows, no complete feature frontier, and it is not added
to the fit matrix.

## Acceptance Evidence

- `accept_final_data_factory.py`: 6/6 green.
- `accept_scale_profile.py`: green.
- `accept_data_factory_contracts.py`: green.
- `accept_phase_b_observations.py`: 28/28 green.
- `accept_predictor_feature_gating.py`: 5/5 green.
- `accept_gate_dose_pilot.py`: 7/7 green.
- `accept_autonomous_loop.py`: green, including crash-resume, typed rows,
  generation isolation, and historical rescue behavior.
- `final_data_factory_audit.py` is read-only and returns `NO_GO` only for the
  honest one-family predictor-readiness blocker.

## Next Action

First resume generation 3 with the normal final command; auto mode now detects
the missing manifest and continues it instead of skipping to generation 4.
Only after that ledger closes should we start the larger campaign. Keep each
scale in its own dataset and manifest. Do not fit or steer the predictor until
the family-held-out and confirmatory audits pass.
