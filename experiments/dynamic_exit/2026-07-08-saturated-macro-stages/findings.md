# Findings: Dynamic Exit on the Saturated Base

## Verdict

PARK. The learned gates stayed effectively closed.

## Evidence

The experiment restored the saturated 57,364,307-parameter checkpoint and
continued it with function-preserving macro-stage gates.

- Seed 0 completed 50,003,968 continuation tokens.
- Stage A final raw score: `-5.9165`
- Stage B final raw score: `-1.7871`
- Expected extra passes: `0.0` for both stages
- Hard-path block overhead: `0.0%`
- Final soft validation loss: `3.25553`
- Paired continuation-control validation loss: `3.25575`

Seed 1 reached 5,013,504 tokens and also used only about `0.0004` expected
extra passes across both stages. At the common 5M-token horizon, the dynamic
arm did not beat continuation control on loss drop.

The gate therefore did not learn useful content-dependent recurrence. The
ponder penalty and the non-positive gate parameterization were plausible
causes, but this run alone could not distinguish policy collapse from harmful
recurrence.

## Follow-Up

The forced-ramp experiment in
`../2026-07-09-forced-ramp-recurrence/` removed the learned policy and compute
penalty. It showed that raw repeated application of the already-trained stages
was strongly harmful, explaining why a gate trained only after saturation had
a rational reason to remain closed.
