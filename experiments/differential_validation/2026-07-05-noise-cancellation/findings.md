# Findings -- differential vs softmax noise-cancellation (2026-07-05)

## Verdict: NO-GO for differential in the frozen base -> softmax at L4/L8/L12

The DECIDING argument is low-regret asymmetry, not the score gap: softmax
is proven AND differential stays addable later as a growth block, while
differential-in-the-base is irreversible. Under the frozen-base + growth
paradigm there is ~zero cost to deferring differential and a real cost to
baking in an unproven component -- so even a coin-flip result gives the
base slot to softmax. The experiment then showed differential does not
even win the coin flip here, which makes the call easy.

The binding gate did its job: it stopped a plausible-but-unproven component
from being baked into the irreversible base.

## What happened

First run (1200 steps) looked like a big differential win at high noise
(seq256: diff 0.62 vs softmax 0.31) and a differential loss at mid noise
(seq128: diff 0.62 vs softmax 0.98). Both were UNDER-TRAINING artifacts.

Diagnostic (3600 steps, lambda_init sweep):

| seq | softmax | diff(li=0.8) | diff(li=0.5) | diff(li=0.0) |
|-----|---------|--------------|--------------|--------------|
| 128 | 0.983   | 0.976        | 0.983        | 0.980        |
| 256 | 0.981   | 0.833        | 0.961        | 0.331        |

- The mid-noise "loss" was pure under-training: at 3600 steps differential
  matches softmax at seq128.
- The high-noise "2x win" was also under-training -- of BOTH arms. Properly
  trained, softmax reaches 0.98 at seq256; the best differential
  (li=0.5) reaches 0.96 -- i.e. differential does NOT beat softmax here,
  it slightly trails.
- lambda_init is very sensitive at high noise (0.5 good, 0.8 worse, 0.0
  collapses to 0.33). The shipped default 0.8 is not optimal on this task.

## Reading

On this synthetic associative-recall task at our scale (seq <= 256),
real subtractive differential shows NO advantage over softmax when both
are trained to convergence. That does not mean differential is broken --
its implementation is correct (unit + independent-reference tests pass),
and its known strengths (long-context multi-needle retrieval, halluci-
nation reduction) live at thousands of tokens, not 256. This task/scale
simply does not demonstrate a benefit that would justify baking a
never-shipped component into an UNFIXABLE base.

## Decisions

1. BASE: L4/L8/L12 = softmax (the plan's mechanical fallback triggers).
   The base's 4 global layers are all softmax -- proven, and it removes
   the risk concentration (3 irreversible layers on a new impl).
2. differential STAYS a growth-time challenger: a valid, tested catalog
   axis to A/B during growth, especially once sequence length is extended
   (the regime where its advantage should appear). Re-test then with a
   lambda_init sweep (0.5 looked best here).
3. The differential code + tests are kept (correct and useful); only its
   BASE placement is dropped.

## Caveats (honest -- none overturn the NO-GO)

- The task SATURATES for softmax (0.98). A baseline at ceiling cannot
  reveal a challenger's edge, so this is "no DEMONSTRABLE advantage on a
  task softmax already solves", NOT "differential is worse".
- The 0.31 -> 0.98 jump for softmax@256 between 1200 and 3600 steps is the
  classic induction-head phase transition (recall forms suddenly after a
  plateau) -- corroborating that the first run caught BOTH arms pre-
  transition, not instability.
- Not iso-capacity/iso-tuned per arm: same lr (3e-4) both, and
  differential's q.k runs on head_dim/2 = 32 dims vs softmax's 64. This
  would only matter if differential had WON; it lost even at its best
  lambda_init, so it cannot flip the verdict.
- Tiny 2-layer model, seq <= 256. Long-context (>1k) multi-needle -- where
  DiffTransformer's published advantage lives -- is NOT tested and is
  deferred to the growth phase (irrelevant to a seq-256 base).
- METHOD NOTE for next time: this synthetic gate is too coarse to
  discriminate axes that both saturate it. Future axis bets at this scale
  likely need a more discriminating probe, or get settled during growth.
