# Efficiency-floor replay findings

## Decision

No efficiency-floor percentile beats the τ=0 control with a powered, pre-registered decision at either scale. A few per-generation cells show a favorable point estimate, but their unbiased-cohort support is too small for a powered decision; the replay therefore does not identify a winning floor.

The minimum reported-cell count is five candidates, as enforced by the acceptance test. M1's observed-effect calculation gives a required n of 3,881,856 in the largest scale-1 N400 comparison (and 856,791 for the largest scale-1 mparam comparison); scale 1 has only 270 independent N400 audit rows. The strongest apparent scale-5 mparam cell requires n=360 while scale 5 has only 55 independent N400 audit rows. These counts are insufficient for a winner declaration; a follow-up must recruit enough independently promoted N400 candidates for the registered comparison.

## Scale-specific result

- `scale_1` (~9M parameters): the unbiased N400 audit population is 270 rows. Stricter floors change selections and some cells reduce cost, but the paired N400 evidence is underpowered; no winner is declared.
- `scale_5` (~28.7M parameters): the unbiased N400 audit population is 55 rows. τ=90 with the mparam denominator has a favorable scale-5 generation-level point estimate, but its required n=360 exceeds the available unbiased population; no winner is declared.
- The FLOP denominator is skipped for both scales because rows record neither total training FLOPs nor the combination of FLOPs/token and trained-token count needed to derive it.

## Gain-multiplier alternative

The measured N125/N50 median gain multipliers differ materially by scale. Scale 1 gives d1 9.47×, d2 5.04×, d3 3.50×, and d4 3.03×. Scale 5 gives d1 16.82×, d2 9.16×, d3 7.08×, and d4 5.51×, reproducing the registered scale-5 pattern without assuming it for scale 1. The rescaled-ranking results are reported as an alternative in the gain-multiplier JSON files; the sparse unbiased selected outcomes do not support replacing the floor or declaring rescaling superior.

## Provenance and censoring

Each JSON output records the input path, byte length, SHA-256 digest, row count, and verified audit-cohort counts. Decision metrics exclude `ranked_promotion`. Every metric cell records `n`, `censored_count`, and an `insufficient_n` flag. Missing values are censored with reasons rather than imputed.
