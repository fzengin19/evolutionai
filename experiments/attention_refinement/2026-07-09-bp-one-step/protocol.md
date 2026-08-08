# Protocol: Softmax + One-Step BP Refinement (backlog P1)

## Status

DESIGN + RUN. Pre-registered BEFORE the claim-grade numbers are seen. The active
run configuration is **Amendment 3** (15M params, seq_len 1024, document-internal
long-document windows only). Source idea:
`docs/plans/2026-07-08-future-ab-experiment-backlog.md` -> "P1 -- Softmax + One-Step
Belief Propagation Refinement". This follows the standing two-tier methodology from
the 2026-07-09 phase-memory gate: the real-corpus micro-LM DECIDES; nothing else does.

## What is being tested (one sentence)

Does letting each token do a SECOND round of message passing over the same attention
graph -- "what my relevant tokens found relevant", `out = W V + lambda * W^2 V`,
lambda init 0 -- improve real-corpus LM training at matched tokens, against BOTH
plain softmax AND the same extra compute spent on plain FFN width?

## Mechanism

`BPRefineAttention` (code/variants.py): standard softmax weights W, then
`out = out_proj(W V + lambda_1 * W (W V))` with one learnable lambda per head,
init 0. Function-preserving: at step 0 it is BIT-IDENTICAL to `SoftmaxAttention`
(unit-tested, module and full-LM level). W is strictly lower-triangular (exact zeros
from the -inf causal mask), so W^2 cannot leak future tokens (unit-tested).

Applied to ALL 3 blocks. Parameter overhead: 8 lambdas per block = 24 total.

## Arms and fairness

| arm | what it is | extra cost vs softmax |
| :-- | :-- | :-- |
| `softmax` | the backbone control | -- |
| `softmax_wide` | FLOP-matched capacity control | +196,992 params, +0 attention |
| `bp_refine_t1` | mechanism under test | +24 params, +1 AV-sized matmul/block |

- BP adds ~no parameters but real compute (one extra `[B,H,L,L]x[B,H,L,D]` matmul
  per block = `SEQ_LEN * inner` MACs per token). The honest capacity control is
  therefore **FLOP-matched**: the same MACs spent on FFN width,
  `ffn_hidden += SEQ_LEN*inner/(2*dim) = 128` (1024 -> 1152). Pre-registered formula;
  this is the "same compute spent boringly" yardstick.
- Everything else identical to the 2026-07-09 phase-memory gate: `data/data.bin`
  (19.98B uint16 tokens) + held-out `data/dev.bin`, read-only memmap, identical
  per-seed batch plans across arms, shared-trunk init bit-copied from the softmax
  reference (for the BP arm this makes the WHOLE model bit-identical at step 0),
  AdamW lr=3e-4 warmup=100 wd=0.1 clip=1.0, bf16 autocast + fp32 loss, tied
  embeddings, GPT-2 std-0.02 init, dim=256 x 3 blocks, seq 256, batch 32,
  2000 steps = 16.38M tokens/arm, seeds 42..46 (5).

## Readouts

Initial/end-of-run val loss, val loss drop, early/late train slope, AUC, tokens/sec,
peak VRAM, NaN/Inf count, learned lambda (knob, mean |lambda| across blocks),
refine_ratio = ||lambda * W^2 V|| / ||W V|| (multi-hop contribution proxy),
attention entropy. Paired percentile bootstrap over per-seed deltas for
bp-vs-softmax, bp-vs-wide, wide-vs-softmax.

## Pre-registered verdict rule (written BEFORE the 2000-step numbers)

`bp_refine_t1` is **PROMOTED** (t2 authorized + candidate for the scale-1 ~5M pilot)
only if ALL of:

1. **Beats softmax:** per-seed (softmax - bp) end-of-run val loss delta > 0 for ALL
   5 seeds (sign-consistent win).
2. **Not beaten by the FLOP-matched control:** the paired bp-vs-softmax_wide CI does
   NOT show wide significantly better (no `reference_better` verdict on val loss).
3. **The knob actually moved:** mean |lambda| >= 0.01 at end of training. If lambda
   stays below this, the mechanism is inert and is PARKED regardless of loss noise.
4. **Acceptable cost:** tokens/sec > 0.5x softmax, VRAM < 2x, zero NaN/Inf.

Otherwise **PARK as a negative result**. Ties are pre-authorized outcomes. We do NOT
escalate steps/scale/lr to manufacture a win. A slope-only win (late slope
sign-consistent but end-of-run val loss not) is flagged for human review, not
auto-promoted. `bp_refine_t2` is run ONLY if the rule above promotes t1.

Interpretation guard: lambda moving away from 0 with a loss TIE means "the model
uses the 2-hop read but it does not pay at this scale/horizon" -- an interesting
negative, same as hybrid_phase_bias in the phase-memory gate. Only condition 1+2
together count as "pays".

## Amendment (2026-07-09, BEFORE the claim-grade numbers were seen)

The first claim-grade launch died mid-seed-44 to a driver-level
`cudaErrorLaunchTimeout` (zero NaN; infra, not mechanism). Before relaunch, the
user mandated three additions -- registered here while only 2 of 5 seeds' console
lines had been observed (seed 42: bp beat both controls; seed 43: bp beat softmax,
lost to wide -- i.e. nothing about the amended readouts was known):

1. **Token budget >= 20M/arm:** steps 2000 -> 2500 (= 20.48M tokens; asserted in
   code). Rationale: a knob-gated feature the model must LEARN to use may need more
   horizon before it pays.
2. **Second data condition `hard`:** train windows drawn from the hardest-20% pool
   of 300k candidates scored by mean unigram surprisal (deterministic rare-token
   proxy; no trained scorer exists before training). The mechanism's theoretical
   edge (multi-hop reads) should matter more on hard text; softmax already saturates
   easy text. The `general` condition carries the VERDICT; `hard` is a SECONDARY
   readout -- a sign-consistent bp win on hard while general ties is flagged
   "targeted-domain signal, human review", never auto-promoted.
3. **Difficulty-stratified + trajectory diagnostics:** end-of-run per-window val
   losses (same fixed windows for every arm; difficulty = consensus mean across
   arms so no arm's own noise picks the split) -> paired deltas per difficulty
   quintile; a fixed hardest-20% dev.bin val plan (`hard_val_loss`); and
   `knob_curve` (lambda over time) -- if lambda is still rising at horizon end,
   that is recorded evidence for a longer-horizon follow-up, not grounds to extend
   THIS run.

The 4-condition verdict rule is UNCHANGED and applies to the `general` condition.
Related idea parked to the backlog (not tested here): complexity-adaptive
refinement depth (t as a function of input) -- a separate mechanism family.

## Amendment 2 (2026-07-09, BEFORE any claim-grade run completed)

User stopped the 9M-model run after observing ONLY seed-42/general of it (bp_t1
beat both controls there: 6.8039 vs softmax 6.8110 / wide 6.8113, knob 0.0334 and
still rising) and mandated a scale-up. Registered before any full verdict existed:

1. **Model ~29M params** (dim 512, 5 blocks, 8 heads x head_dim 64, ffn 2048,
   tied embeddings; was 9M/dim256x3L). "Too-small models can't show the effect."
2. **seq_len 512** (was 256), batch 64, steps 1875 -> **61.44M tokens/arm**
   (>= 50M mandated; assert raised to 50M).
3. **New headline arm `bp_adaptive_t4`** (user idea, pulled from the backlog):
   content-gated refinement, gate = tanh(zero-init proj(x)) per token/head/hop,
   up to MAX_HOPS=4 -- the model LEARNS when to hop and how deep; easy text keeps
   gates shut (exact softmax), hard text can open 4 hops. Fixed `bp_refine_t1`
   stays as the attribution control (is dynamism worth anything over fixed?).
4. **softmax_wide re-matched** to the adaptive arm's worst case (4 extra AV
   matmuls): ffn_hidden 2048 -> 3072 (delta 1024). This OVER-controls t1
   (conservative, in the controls' favor).
5. **Train conditions:** `general` only (the VERDICT). The hard-TRAIN condition
   is dropped from the default run -- the "does it pay on hard text" question is
   answered by the FREE readouts (fixed hard val plan + difficulty-stratified
   per-window quintiles + hop_usage profile), and the compute budget went to
   model scale instead. The `hard` condition machinery remains available via
   --conditions.
6. Seeds 42-44 (3) to fit the wall-clock budget at the larger scale; the primary
   readout remains all-seed sign consistency (now 3/3) + paired CI.

The 4-condition verdict rule is UNCHANGED, applied per mechanism arm (t1 and
adaptive independently). Honest limitation, recorded: at seq 512 the long-context
promise of multi-hop (100k+ contexts, early-detail retrieval across topic drift)
is NOT what this test measures; this gate only decides whether content-gated
multi-hop pays AT ALL on real corpus at matched compute. A win here authorizes a
long-context follow-up, not a long-context claim.

## Amendment 3 (2026-07-09, BEFORE the seq-1024 claim-grade run)

The user stopped the 29M/seq512 direction before a full verdict and changed the
test target: a smaller but still non-toy model at **seq_len 1024**, trained only on
coherent 1024-token segments from documents longer than the context. This amendment
supersedes Amendment 2 for the active run.

1. **Model ~15M params:** dim 384, 3 blocks, 8 heads x head_dim 48, tied embeddings,
   ffn_hidden 1536 for the base/BP arms. Observed parameter counts:
   `softmax` 15,395,712; `bp_refine_t1` 15,395,736; `bp_adaptive_t4` 15,432,672.
2. **seq_len 1024:** batch 16, micro_batch 8 (two gradient-accumulation chunks),
   default steps 3750 -> 61.44M tokens/arm. Claim-grade runs are rejected below
   50M tokens/arm.
3. **Document-internal sampling only:** `data.bin` and `dev.bin` use EOS id 2 as a
   document separator. Every training and validation window is sampled from a
   document with at least `SEQ_LEN + 1` tokens, and the window never crosses EOS.
   The "general" condition now means token-fair sampling from this long-document
   pool, not arbitrary memmap windows.
4. **Hard readout remains document-internal:** the hard train/val pools are the
   highest-surprisal 20% subset of the same long-document candidate pools. No hard
   metric is allowed to use boundary-crossing windows.
5. **softmax_wide is still a compute control:** it is FLOP-matched to the adaptive
   arm's worst-case four extra AV matmuls, so it grows to ~20.1M parameters
   (`ffn_hidden` 3584). This deliberately favors the boring control; BP must beat
   both plain softmax and this extra-capacity control to claim a real win.
6. **Crash durability:** partial progress is written atomically after every
   completed arm, not only after a full seed. A power cut should lose at most the
   currently running arm.

The verdict rule remains unchanged except that all "general" readouts are now
long-document readouts. This run does **not** claim 100k-token reasoning; it tests
whether the BP/adaptive mechanism pays at a realistic 1024-token coherent-context
micro-LM setting before spending scale-1 training budget.

## Non-goals

- Not a general belief-propagation implementation (no iterative marginals, no
  factor graph); this is the cheapest falsifiable probe of the idea.
- Not optimizing the extra matmul; measured cost is reported, not tuned.
- No synthetic tasks at all this time: the mechanism is a strict softmax superset
  with unit-tested parity, so the pre-flight role is covered by test_parity.py +
  the 150-step real preflight.
