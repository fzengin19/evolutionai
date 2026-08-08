# Findings: base eta sweep (sf_normuon, BASE_RUN_SPEC architecture)

Date: 2026-07-02. Verdict: **WINNER eta = 0.01** (committed into
`BASE_RUN_SPEC.lr` in the same change). All arms CRN-identical (first
batch digest 2e191c399b677d75, pinned plan mb=31 @ ~13.7 GB, 1091
steps/arm, same fixed val stream).

## Arms (full pinned budget, fixed-stream val)

| eta | step 200 | 400 | 600 | 800 | 1000 | final (1091) | status |
|---|---|---|---|---|---|---|---|
| 0.005 | 5.7844 | 5.0244 | 4.6606 | 4.4650 | 4.3379 | 4.2925 | valid |
| **0.01** | 5.6258 | 4.9396 | 4.6160 | 4.4394 | 4.3231 | **4.2810** | valid |
| 0.02 | NaN'd | -- | -- | -- | -- | -- | INVALID (diverged; 421 discarded steps) |

Decision rule (pre-registered): lowest final fixed-stream val across
valid arms; 0.2% relative tie -> smaller eta. Gap = 0.27% relative
(outside the tie margin) -> 0.01 wins outright.

## Notes

- The 200-step spot-check (AMENDMENT 3, `results/short_eta_0p01.jsonl`)
  correctly predicted the winner; but note the gap SHRINKS with horizon
  (0.158 @200 -> 0.0115 @1091) -- short-horizon leads overstate the
  long-run edge; the full arm was the right call.
- eta=0.01 puts the sf_normuon RMS step at ~2e-3, at the measured
  thrash edge; the full arm showed NO bad steps (steps_used == 1091,
  monotone val curve). 0.02 (RMS ~4e-3) remains fatal.
- The two challenger auto-eta optimizers (DA/DF, experiments/auto_eta/)
  both lost to the swept constant on this budget; distance telemetry
  rides the long run (distance-aware plan Stage 1) for a later informed
  retry.

## Outputs

`results/winner.json` (winner_eta=0.01, crn_first_batch_identical=true),
per-arm jsonl files, `results/plan.json` (pinned plan), spot-check
`results/short_eta_0p01.jsonl`.
