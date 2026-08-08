# Fidelity A/B (dim 320) -- findings

## VERDICT
**On the production-scale dim 320 / 12-block model, SF-NorMuon BEATS
EmbeddingAware head-to-head, fence-confirmed.** The dim128 toy verdict
(KEEP embedding-aware) was WRONG -- the toy model mispredicted the sign.

```
dim320  n=800:   mean_delta=+0.2881  ci=[+0.2386,+0.3327]  verdict=WIN
dim320  n=1600:  mean_delta=+0.3337  ci=[+0.3065,+0.3579]  verdict=WIN
```
`delta = val_EmbeddingAware - val_SFNorMuon`; positive => SF lower loss.
best LR per arm (swept): SF 0.01, EmbeddingAware 0.0005.

EXP-003 fence: the advantage did NOT shrink on the budget-doubling
(800 -> 1600) -- it GREW (+0.288 -> +0.334), CI still excludes 0 in SF's
favour. Confirmed, not a short-horizon artifact.

## Reconciliation with the dim128 run (the point of this experiment)

| model | n=1600 mean_delta | verdict |
|---|---|---|
| dim128 / 4L (toy) | **-0.104** | KEEP embedding-aware |
| dim320 / 12L (prod-scale) | **+0.334** | PROMOTE sf_normuon |

**The toy FLIPPED THE SIGN.** This is the headline finding: the dim128
A/B is unreliable for optimizer decisions -- it gave the opposite
verdict. Future optimizer A/Bs must run on a production-scale model. The
user's "growing the model gives a more accurate result" instinct is
strongly vindicated.

Why the flip is plausible: SF-NorMuon's equal-weight iterate average
(X = sum Z_i / t) is a variance-reduction mechanism whose benefit grows
with model size / problem difficulty; on the tiny dim128 model the
averaging penalty (early high-loss iterates dominate the average) is not
repaid, but on dim320 it is. Also: EmbeddingAware needed a tiny LR
(0.0005) at dim320 while SF tolerated 0.01 -- a 20x larger constant step,
the known schedule-free LR-robustness property.

## IMPORTANT caveats before flipping the production default

This A/B is a fair RELATIVE comparison, but it is NOT yet a
"switch the default" decision:

1. **EmbeddingAware ran WITHOUT its production Wsd schedule.** Both arms
   ran at a constant swept LR. In production EmbeddingAware uses a
   warmup/plateau/decay schedule, which may improve it. The clean
   default-change comparison is SF-NorMuon (no schedule) vs
   SCHEDULED-EmbeddingAware. That is a separate follow-up.
2. **Regime:** this is the base model, fp32, no growth. The campaign is
   bf16 + growth. sf_normuon is now probe-safe in the growth path, so a
   growth-path A/B is the other follow-up.
3. **Not parameter-free.** SF still used a hand-swept constant eta
   (0.01). It removes the SCHEDULE, not the step-size choice.

## What this DOES establish
- SF-NorMuon is a strong, fence-confirmed challenger on the real model,
  not the loser the toy claimed.
- The toy-model A/B harness mispredicts optimizer verdicts -> use dim320.
- Schedule-free is worth promoting to a first-class campaign option (it
  already is available + probe-safe), and worth the two follow-ups above
  before changing the default.

Production default is UNCHANGED pending the two follow-ups, but the
evidence now favours SF-NorMuon at scale.
