# Gate-Dose Pilot Findings

Date: 2026-07-15

## Run record

Primary pilot manifest:

`results/scale_1/gate_dose_pilot/gate_dose_scale_1_seed17/manifest.json`

- 12 fixed candidates, selected before outcomes with seed 17.
- Policies: `current`, `gate_0p10`, `gate_0p20`.
- Horizons: N50 and N400.
- Cells: 72/72 completed.
- Hard stops: 0 (no NaN, Inf, OOM, construct failure, or identity failure).
- Base checkpoint SHA-256: `0c5ae279244f14d15e8d467e3bd071495b290caef833f4f4c4fbe88a1230256a`.
- Device path: CUDA, batch 128, sequence length 256, fused CE enabled.
- Main scale-1 dataset was not mutated.

## Token budget reality

Each probe step saw `128 * 256 = 32,768` tokens.

- N50: 1,638,400 tokens per candidate-policy cell.
- N400: 13,107,200 tokens per candidate-policy cell.
- N1000: 32,768,000 tokens per candidate-policy cell.
- The N400 part of this pilot used 36 cells, about 471,859,200 probe tokens in total.
- The base checkpoint had already consumed about 1,491,124,224 tokens.

The new island is the only trainable part during a probe; the base is frozen.
The island optimizer has a 200-step warmup. Therefore N400 spends half its
steps in warmup, which is a serious limitation for judging long-horizon gate
adaptation.

## Observed results

Standard median loss improvement (`loss_drop_vs_base_last_window`):

| Policy | N50 | N400 | Median initial loss jump |
|---|---:|---:|---:|
| current | +0.0000339 | +0.0002713 | +0.00000048 |
| gate_0p10 | -0.0000672 | +0.0002191 | +0.0012978 |
| gate_0p20 | -0.0010828 | +0.0002187 | +0.0046077 |

Interpretation:

- Larger initial gates cause a real finite shock.
- At N50, the 10% and 20% arms are often still worse than the frozen base.
- By N400 all 12 candidates in all three arms have positive loss improvement.
- The high-gate arms recover by N400, but they do not beat the current arm in
  this 12-candidate pilot. This is evidence about this policy/checkpoint, not a
  population-level verdict.

Gate movement:

- Current N400 final gate median: about 0.0101.
- 10% arm N400 final gate median: about 0.0117.
- 20% arm N400 final gate median: about 0.0146.
- The 10% and 20% gates start high but are driven back toward a low gate by the
  optimizer. High initial exposure is therefore not the same as sustained high
  integration.

Hidden-output contribution relative to the base at attach time:

- Current: about 0.000015.
- 10%: about 0.0148.
- 20%: about 0.0296.

At N400 the live contribution settles near 0.0052, 0.0055, and 0.0058 for
current, 10%, and 20% respectively. This supports the claim that the pilot
exposed a stronger initial perturbation, but it does not show that stronger
exposure gives higher long-term capacity.

Anchor retention also shows the expected early cost:

- N50 anchor mean delta medians: current about -0.000004, 10% about +0.000102,
  20% about +0.000580. Positive means the grown candidate is worse on anchors.
- N400 anchor mean delta medians: current about -0.000147, 10% about -0.000170,
  20% about -0.000153. All three are better than the base on average by N400,
  but the current arm has the highest improved-anchor fraction (about 0.69 vs
  0.63 and 0.59).

## Current conclusion

The pilot supports a refined version of the hypothesis:

> A larger initial gate reveals compatibility shocks that the current tiny gate
> hides. Some shocked candidates can recover by N400.

It does not support the stronger claim:

> The candidate that tolerates a large gate is automatically the most capable
> or the best long-term Lego.

A harmless candidate can be inactive, and a useful high-capacity candidate can
need a longer recovery window. The N50-to-N400 rank correlations in this tiny
pilot are weak and should not train the production predictor.

## N1000 extension run record

The planned extension was executed on 2026-07-15:

`results/scale_1/gate_dose_pilot/gate_dose_scale_1_seed17_n1000_extension/manifest.json`

- Same 12 candidate ids, seed 17, and parent pilot membership.
- Same parent checkpoint SHA-256: `0c5ae279244f14d15e8d467e3bd071495b290caef833f4f4c4fbe88a1230256a`.
- Policies: `current`, `gate_0p10`, `gate_0p20`.
- Horizon: N1000 only; 36/36 cells completed.
- Hard stops and safety failures: 0.
- Elapsed time: 14,883.5 seconds (about 4.13 hours).
- `main_dataset_mutated: false`.
- Extension observations SHA-256: `89d8f95e2b9465e9bbf1e2c1cb8576f1d20969e5626d404a0ab6a5f2bd42575f`.
- Extension manifest SHA-256: `4e3703727edec25e665dc91959a649167ce7d26c0fb4c3503727c8b9e871c6ca`.
- Parent N50/N400 observations SHA-256: `c79a569fc31b07198363df296c8533f0b5232a32063c2d10e23cebc35c3d56fb`.

N1000 uses 32,768,000 tokens per cell and 1,179,648,000 tokens for the full
36-cell extension. The output is isolated from the production dataset.

## N1000 results

`loss_drop_vs_base_last_window` is the primary comparable improvement metric;
positive means the grown model is better than the frozen base in the final
window. All 12 candidates were positive under every policy.

| Policy | Median final-window improvement | Mean | Median initial loss jump | Median final gate |
|---|---:|---:|---:|---:|
| current | +0.0010854 | +0.0014291 | +0.00000048 | 0.02129 |
| gate_0p10 | +0.0010246 | +0.0013700 | +0.0012978 | 0.02413 |
| gate_0p20 | **+0.0011935** | **+0.0014663** | +0.0046077 | 0.02945 |

Paired against `current`, `gate_0p10` won 6/12 candidates (median difference
-0.0000273), while `gate_0p20` won 7/12 (median difference +0.0000575). These
are small differences in a 12-candidate sample, so they do not justify a
production-wide gate change by themselves.

The larger gates still create the expected finite shock, but the shock is not
permanent. The median loss recovered from the attach point was +0.00183 for
`current`, +0.00276 for `gate_0p10`, and +0.00571 for `gate_0p20`. The optimizer
pulled the large gates down: the 20% arm ended near 0.0295 rather than staying
near 0.20. This means a large initial gate is an exposure test, not a sustained
20% integration regime.

All probes had alive gradients (`island_grad_alive_ratio = 1.0` median), passed
identity, and had no divergence, NaN/Inf, dead-gradient, or loss-spike flag.
Anchor mean-delta medians were -0.00119, -0.00122, and -0.00139 for current,
10%, and 20% respectively; negative is better. The median improved-anchor
fraction was 1.0 for all three arms.

## What N1000 changes

The candidate ranking at N1000 is much more stable across gate policies than
the N400 ranking: Spearman rho is 0.94 (`current` vs 10%), 0.87 (`current` vs
20%), and 0.98 (10% vs 20%). The same candidates tend to remain good after the
long run, regardless of the initial gate.

After filtering the parent file explicitly to `N=400`, N400-to-N1000 rank rho
is 0.84 for `current`, 0.81 for 10%, and 0.73 for 20%. Thus N400 is a useful
early proxy in this cohort, although it is not a replacement for the N1000
endpoint. The very low values (0.23, 0.01, -0.19) from an earlier draft were
an analysis mistake: the combined N50/N400 file was read without filtering the
horizon, so its first N50 row per candidate was used. The raw observations and
the N1000 run are unchanged; this report is corrected on 2026-07-15.

N50 remains the weak point: it captures the initial shock and early recovery,
but should not be used alone as the final capability label. N400 can be kept as
a cheaper trajectory feature, while N1000-or-longer remains the confirmatory
outcome.

## Decision and next path

1. Keep the production gate policy unchanged for now. The 20% arm has the best
   N1000 median by a small margin, but the sample is too small for a permanent
   policy decision.
2. Use N1000-or-longer outcomes as the confirmatory target when training the
   predictor; N50/N400 remain early trajectory features, not the final label.
3. Do not merge these 36 extension rows into the main training dataset yet.
   First run the planned falsification/holdout analysis with candidate identity
   fixed and policy treated as an explicit feature or separate arm.
4. If a production gate experiment is approved later, use a new seed and a
   fresh candidate cohort. Do not tune the gate on these same 12 outcomes.

## Follow-up implementation status (2026-07-15)

- Added the confirmation-only target
  `quality_n1000_loss_improvement` to the typed target registry. It reads the
  N1000 final-window metric and requires `after_n400` features.
- Added a registry acceptance check proving that N1000 fields are excluded from
  the input view.
- Current scale-1 data can produce only 3 fit examples for this target and 6
  confirmatory examples. This is intentionally below any training threshold;
  no N1000 predictor was fitted.
- Acceptance results: data-factory contracts GREEN, Phase B observations
  `28/28`, predictor feature-gating `5/5`, gate-dose pilot `6/6`.
- The ladder acceptance reached its CPU checks but its final GPU-only check was
  not run in the current CUDA-less environment.
- Added a separate fresh-cohort mode to the gate-dose runner. A dry run with
  seed 18, 32 candidates, N1000, and `current` only resolved to an isolated
  output path without touching the main dataset. The old seed-17 extension
  command remains unchanged; the fresh run has not been started.
