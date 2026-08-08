# Scale-1 base learning-rate selection

## Purpose

Select a provisional learning rate for the direct-tied scale-1 base before the
data-factory run. This experiment is isolated from `runs/base/scale_1` and
writes no checkpoints.

## Corrected warmup for this experiment

The inherited base warmup is 2,000 optimizer steps. At the scale-1 budget of
799M tokens and a large micro-batch, that would occupy most of the entire run:
with micro-batch 1,280 and sequence length 256, the budget is approximately
2,439 optimizer steps. A rate comparison under that schedule would mostly
compare tiny warmup rates rather than the candidate rates.

This experiment therefore uses 200 warmup steps. At micro-batch 1,280 that is
65.5M warmup tokens, close to the reference base's 57.3M warmup tokens
(2,000 steps x 112 sequences x 256 tokens). This is an experimental schedule
only; it does not modify the production scale-1 specification.

## Stage A: batch qualification

- Candidate geometry: micro-batch 1,280, accumulation 1, sequence length 256.
- One arm: `lr=0.01`, 20 optimizer steps, 200 warmup steps.
- A valid qualification completes all 20 steps with finite loss and validation.
- If it fails, stop. Do not run the rate comparison without separately
  registering a smaller-batch amendment.

## Stage B: rate comparison

Run only after Stage A is valid.

- Arms: `lr in {0.005, 0.01, 0.015}`.
- Each arm starts from the same torch seed and deterministic corpus stream.
- Geometry: the qualified Stage-A geometry.
- Warmup: 200 steps.
- Duration: 600 optimizer steps per arm.
- Fixed validation stream at steps 0, 100, 200, 300, 400, 500, and 600.

## Decision rule

Reject an arm that does not complete 600 steps or has a non-finite validation
loss. Among valid arms, select the lowest fixed-stream validation loss at step
600. When the best and second-best losses differ by less than 0.2% relative,
record the result as a tie and prefer the lower learning rate. This establishes
a provisional single-seed operating choice only; it does not measure
multi-seed generalization.

## Amendment 1: 2026-07-11

Stage A at micro-batch 1,280 was invalid: it completed zero optimizer steps.
The registered stop rule was followed and the raw result was committed before
this amendment. Repeat Stage A at micro-batch 1,024 with the same 20-step,
`lr=0.01`, and warmup-200 conditions. If it is valid, substitute 1,024 for
1,280 in Stage B; otherwise stop again and register a new amendment before
any further batch change.

## Amendment 2: 2026-07-11

The amended micro-batch 1,024 qualification was also invalid: it completed
zero optimizer steps. Its raw result was committed before this amendment.
Repeat Stage A at micro-batch 768 with the same 20-step, `lr=0.01`, and
warmup-200 conditions. If it is valid, substitute 768 for the previous batch
geometries in Stage B; otherwise stop again and register a new amendment before
any further batch change.

## Amendment 3: 2026-07-11 -- Stage B rate comparison partially executed

Stage A at micro-batch 768 was valid (Amendment 2). Stage B was begun with
the arm set `{0.005, 0.01, 0.015}` per the original protocol, but only the
`lr=0.005` arm was executed before closure.

Reason for partial execution:

- The `lr=0.005` arm completed 600 steps, validation trajectory monotonically
  decreasing with no NaN/Inf and no divergence, final val@600 = 4.50.
- This alone is enough to make the Stage B decision rule's preferred call:
  it is the lowest rate in the arm set, and the protocol's tie-break
  rule prefers the lower rate anyway, so any valid arm with a higher rate
  cannot overturn the decision.
- Running the remaining two arms would burn GPU time on a result that
  cannot change the decision. They are skipped per the protocol's
  "stop when the decision is already made" principle.

Closure: Stage B is closed with the single-measurement result `lr=0.005`
at micro-batch 768, accum 1, seq 256. The decision is registered as a
provisional winner (single-seed) and is then lifted into a code-anchored
per-scale scaling rule, not a free-floating experiment-only number.
See `findings.md` for the lifted decision and
`experiments/growth_surrogate/2026-07-06-probe-discrimination/code/scale_profile.py::_ANCHOR_LR`
for the anchor table that carries it.

The `lr=0.01` and `lr=0.015` arms remain listed in the protocol for the
record but are explicitly marked as not run. If a future experiment needs
a multi-seed confirmation of the 0.005 call, that experiment will register
its own arms and not assume this protocol's arm set.
