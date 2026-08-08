# Fidelity A/B: SF-NorMuon vs EmbeddingAware at dim 320 -- pre-registration

- **Topic:** optimizer A/B fidelity re-check (production-scale model)
- **Date registered:** 2026-06-29 (BEFORE the conclusive run)
- **Lineage:** the `../2026-06-29-sf-vs-embed-direct/` verdict (KEEP
  embedding-aware; SF behind, gap closing) was reached on the dim128 /
  4-block TOY model. This re-runs the SAME head-to-head on a
  production-scale dim 320 / 12-block model to test whether the toy
  mispredicts. The user's "growing the model gives a more accurate
  result" lever: fill VRAM via a bigger MODEL (not a bigger batch), so
  the gradient-noise regime is unchanged and the comparison stays fair.

## Question
Does the dim128 verdict (EmbeddingAware beats SF-NorMuon head-to-head)
HOLD on a production-scale dim 320 model, or did the toy mispredict?

## What is fixed vs changed (vs the dim128 run)
- **Changed:** model = dim 320 / 12 blocks / head_dim 64 (the production
  base shape), via `--dim 320 --layers 12`. This fills far more VRAM
  (more representative capacity) at the SAME micro-batch.
- **Fixed (so the only axis is model size):** micro-batch 4, seq_len
  2048, fp32 full-logits + MATH SDPA (CRN bit-exactness), seed 42,
  `--mode direct`, the swept-LR-per-arm + paired_bootstrap_ci + margin
  5e-5 decision rule. Micro-batch is held fixed deliberately -- raising
  it would change the gradient-noise regime and confound the comparison
  (the project's fill-VRAM rule: comparative runs fill via model, never
  batch).
- **Throughput:** `--val-every 8` (Fix-1; ~2x, de-autocorrelated CI).

## Decision rule (unchanged)
- SF PROMOTED only if its paired CI excludes 0 in SF's favour AND |mean|
  > 5e-5; else KEEP EmbeddingAware. SF not assumed superior.

## Reconciliation rule (the point of this run)
- **dim320 AGREES with dim128 (EmbeddingAware ahead):** the verdict is
  confirmed across scales -> high confidence. KEEP embedding-aware.
- **dim320 DISAGREES (SF ahead or even):** the toy model mispredicted ->
  that is itself the finding; re-open the optimizer-default question on
  the production model and do NOT trust the dim128 number.
- Either way the committed dim128 result stays a valid, pre-registered
  data point -- it is NOT overwritten.

## Budgets + fence
- Conclusive 800 then 1600 paired steps (the dim128 fence pair, for a
  direct comparison). EXTEND only if the CI straddles 0. The dim320 model
  is slower per step (bigger model) -- this is a fidelity run, expected to
  cost more wall-time than the toy; that is the throughput/fidelity
  trade, not a regression.

## Status
- PENDING conclusive run. Smoke (4 steps) confirmed dim320/bs4/seq2048
  builds + runs without OOM under the fp32 full-logits path. Result +
  reconciliation -> findings.md.
