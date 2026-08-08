# Protocol: Recurrent Macro-Stages with Dynamic Exit on the Saturated Base Checkpoint

## Status

PRE-REGISTERED before any continuation result exists. This task builds
infrastructure, protocol and tests ONLY: the long GPU comparison is NOT
launched by the agent; the user launches it after reviewing this
infrastructure. The parent checkpoint and the completed BP experiment
(`experiments/attention_refinement/2026-07-09-bp-saturated-checkpoint/`,
`.../2026-07-09-bp-one-step/`) are read-only and are never modified.

## Research question (one sentence)

Can the saturated 57.36M base checkpoint gain renewed loss improvement by
reorganizing its EXISTING blocks into recurrent macro-stages that decide,
per content, whether another complete stage pass is worth its compute?

## Audited starting point (from the file, not assumed)

See `results/checkpoint_audit.json` (`code/checkpoint_audit.py`, read-only):

- checkpoint `runs/base/main/checkpoints/ckpt_step_0000157204.pt`,
  SHA256 `eeb58ff2308d1691ca36ef8f852764581b9926b3d891afd75b707f88dea6f4f6`,
  step 157,204, consumed tokens 5,151,260,672, trainable params 57,364,307.
- 16 hybrid blocks; attention kinds `[sparse, mamba2, sparse, mamba2,
  softmax, mamba2, sparse, mamba2, softmax, mamba2, sparse, mamba2,
  softmax, mamba2, sparse, softmax]`; cross kinds: blocks 0..8 `none`,
  blocks 9..15 `hyper` (FiLM `gamma*x+beta` conditioned on `prior[-1]`,
  i.e. the input of the immediately preceding block).
- Regimen: dim 448, 7 heads x 64, qk_norm, SwiGLU ffn_mult 3, factorized
  emb rank 320, vocab 26,112, seq_len 256, `sf_normuon` (schedule-free,
  lr 0.01, wd 0.05), bf16 autocast; optimizer + sampler + RNG states all
  present in the checkpoint; frozen val stream (40x8x256) stored in it.
- Saturation evidence: val 3.25483 -> 3.25503 over steps 155k -> 157k.

Every derived checkpoint records `parent_path`, `parent_sha256` and a
`migration_id` in its `extra` payload. The parent file is never written,
renamed or moved.

## Function-preserving macro-stage migration (exact mapping)

The LOADED `MindNetwork`'s block module instances and weights are reused
as-is (a wrapper holds the loaded network; nothing is reconstructed or
re-initialized). Code-indexed grouping (human-readable 1-16 in parens):

- `stem`      = blocks [0, 4)   (layers 1-4), one pass
- `stage A`   = blocks [4, 8)   (layers 5-8), recurrent, max 3 total passes
- `stage B`   = blocks [8, 12)  (layers 9-12), recurrent, max 3 total passes
- `synthesis` = blocks [12, 16) (layers 13-16), one pass

Note: all crosses inside stage A are `none`; inside stage B blocks
9/10/11 carry `hyper` crosses whose taps (`prior[-1]`) are WITHIN-stage
values; synthesis blocks 12..15 all carry `hyper` crosses. Block 12's
tap is the input of block 11 -- a stage-B internal value -- which is why
recurrence must blend the recorded per-block inputs, not just the stage
output (see below).

Migration invariants (unit-tested):

- every original parameter loads strictly and remains bit-identical;
- the restored optimizer state stays attached to the same parameter
  objects; only the 2 new halting gates get fresh optimizer state
  (island warmup 200, 2D wd = base 0.05, 1D wd = 0);
- with both gates at their zero init (= HALT after one pass), logits and
  loss are BIT-IDENTICAL to the parent model on several fixed batches;
- the old state round-trips through a derived checkpoint (save -> load
  -> bit-equality, including the parent sub-state vs the parent file).

## Dynamic recurrence (the mechanism)

The fixed-iteration `ExitGate` in `evolutionai/` is NOT reused; this is
a new, content-dependent halting policy owned by the experiment.

Per recurrent stage S over blocks [s, e):

- The stage always executes its first pass. A pass runs the ORIGINAL
  per-block step (`cross -> block`) for i in [s, e), sharing the stage's
  weights across passes; Q/K/V, attention, Mamba and FFN are recomputed
  from the updated hidden state on every extra pass.
- Halting gate (per stage, the ONLY new parameters):
  `g_t = clamp(tanh(w . x_t + b), min=0)` per token, `w` (1 x 448) and
  `b` zero-initialized => `g == 0` exactly at init (HALT; the feature is
  architecturally present but the initial policy is one pass), gradient
  alive (`tanh'(0) = 1`, clamp passes the boundary).
- `g_t` is the CONTINUE weight. ACT-style cumulative weighting with hard
  cap 3 total passes: `c_2 = g(y_1)`, `c_3 = g(y_2) * c_2`.
- Prior-tuple discipline: the pre-stage prefix of the `prior` tuple is
  captured ONCE and reused verbatim by every pass (external taps are
  never re-accumulated); within-stage entries are rebuilt from the
  current pass; downstream sees exactly ONE `prior` entry per block.
- The stage's recorded per-block inputs are blended with the SAME
  per-token weights as the stage output, so downstream hyper taps read
  states consistent with the blended output; at init (halt) they equal
  the original first-pass values bit-exactly.

Two explicitly separated execution paths:

1. **Training surrogate (soft, dense)** -- differentiable; ALWAYS
   computes the 2 extra candidate passes per stage and mixes
   `y_t = y_{t-1} + c_t * (pass(y_{t-1}) - y_{t-1})` per token. This
   path pays the maximum recurrence cost every step (honestly reported
   as the training cost; at init the mixed output is bit-identical to
   one pass because `c == 0` exactly).
2. **Hard inference** -- per-SAMPLE (sequence-level) halting decision:
   continue iff `mean_t g_t > 0.5`. Halted samples DO NOT execute
   another stage pass (gather continuing samples, run the stage only on
   the subset, scatter back). Call counters + profiler tests prove real
   skipped block calls and reduced latency. A masked-but-computed
   update is not dynamic inference and is not presented as such.

Causality: the soft path is fully causal (each token's gate reads only
that token's own hidden state; each pass's attention is causal) and is
unit-tested for no-future-leak. The hard path's sequence-level decision
aggregates over the whole window; its val loss is therefore reported as
a DEPLOYMENT metric with this caveat stated, never as the primary
quality metric.

Primary quality metric: SOFT-path validation loss (the objective being
trained). Hard-path val loss, call counts and latency quantify the
deployable compute saving.

## Compute control (pre-registered constants)

- Ponder regularizer: `loss = CE + lambda * mean(c_2 + c_3)` averaged
  over tokens and stages (= expected extra passes), `lambda = 0.02`
  default (CLI-overridable, logged). The model cannot buy quality by
  blindly using every pass.
- Hard-decision threshold `theta = 0.5` on the per-sample mean continue
  score.
- Initial target: average hard-inference overhead < 25% block-compute
  equivalent. NOT a hidden success criterion -- the complete
  quality/compute Pareto curve (soft val loss, hard val loss, expected
  and hard pass counts, halt fractions after 1/2/3 passes, tokens/sec,
  prefill latency, peak VRAM) is reported regardless.

Recorded at every eval point (per stage A and B separately): expected
pass count, hard pass count, fraction halting after 1/2/3 passes, gate
score mean/std/histogram summary, block-equivalent compute overhead;
end of run: gate-use correlation with per-window loss/difficulty.

## Hyper and Mamba correctness

- External hyper taps are captured from the original forward path once
  per stage entry; the same external residual/modulation source is
  never re-accumulated across recurrence passes (unit-tested: prefix
  entries bit-identical across passes; outer `prior` length stays 16).
- Mamba2 recurrence purity under the training/prefill path: repeated
  calls on the same input are bit-identical; no persistent state is
  mutated (unit-tested).
- **Known limitation (stated, not claimed otherwise): cached
  token-by-token DECODE is NOT implemented in this experiment.** The
  mamba2/sparse/softmax axes here run full-sequence (training/prefill)
  only; iteration-indexed decode caches are out of scope.

## Arms (prepared now, run later by the user)

1. `continue_control` -- the exact parent model continued normally
   (mandatory baseline; measures what plain tokens do to a saturated
   model).
2. `dynamic_exit` -- the function-preserving migrated model with
   recurrent stages A and B (soft surrogate + ponder loss in training).

Both arms: same parent checkpoint + optimizer state; identical CRN
minibatches per paired sampler seed (seed 0 = the checkpoint's own
continuation; seed k = base_seed + 1000k, same cursor/epoch); original
tokenizer/corpus/seq_len 256/precision/optimizer recipe; the
checkpoint's frozen val stream + one shared fixed hard subset
(hardest-20% unigram-surprisal dev windows); eval at step-0 and every
5M tokens; 50M tokens per arm per seed default (CLI-configurable);
3 paired seeds default; equal-token PRIMARY, equal-wall-clock reported
separately. The executed micro-batch/accum plan is measured before the
campaign and applied UNIFORMLY to both arms preserving the effective
batch (128 windows/step) and exact window order (an execution amendment
records the measured choice; the base plan is micro 128 x accum 1).

## Pre-registered verdict rule

The primary claim is NOT "loss decreased". `dynamic_exit` is useful ONLY if
ALL of:

1. paired val-loss advantage over `continue_control` at matched tokens,
   sign-consistent across ALL paired seeds (bootstrap CI reported);
2. no NaN/Inf, no checkpoint drift (resume/round-trip tests stay green);
3. gates vary with content: per-sample hard decisions are neither all-halt
   nor all-continue (if gates saturate to ALWAYS use every pass, dynamic
   halting FAILED even if loss improves -- reported as such);
4. a meaningful quality/compute Pareto point (reported curve; the <25%
   overhead target is a design aim, not a gate).

Failure modes are pre-authorized outcomes: gates stay shut (inert) =>
PARK; gates open but no paired advantage => "used but does not pay" =>
PARK; gates always-on => "dynamic halting failed" even with better loss.
No escalation of tokens/steps/lr to manufacture a win.

## Mandatory tests (all must pass before any long run)

1. strict old-weight equality after migration (bit, every tensor)
2. parent vs migrated bit-exact logits AND loss at initial halt (several
   fixed batches)
3. original optimizer-state preservation (bit, vs the file)
4. new gate gradient alive at the zero-init state
5. causal no-future-leak on the soft path (gates forced ON)
6. recurrence recomputes attention/Mamba/FFN from the UPDATED hidden
   state (pass-2 raw output differs from pass-1; determinism holds)
7. maximum iteration bound (never more than 3 total passes)
8. forced-halt => exactly one pass everywhere; forced-continue => max
   passes (both paths)
9. hard-inference call-count reduction + measured latency reduction on a
   half-halting batch (profiler-backed; masked-dense is not accepted)
10. external hyper tap non-accumulation across passes
11. mamba2 repeated-call purity (training/prefill)
12. deterministic CRN batch equality across arms
13. derived checkpoint round-trip (incl. parent sub-state bit-equality
    and parent_path/parent_sha/migration_id recording)
14. atomic progress writes; torn-write + crash-safe resume
15. no mutation of the parent checkpoint or the existing BP experiment
    results (hash before/after the suite)
16. `py_compile` on all experiment files

## Durability

Atomic (tmp+fsync+rename) progress manifests at every eval point;
periodic atomic per-arm checkpoints; each arm resumes independently from
its own newest checkpoint; `STOP` file requests a graceful stop at the
next step boundary. The parent checkpoint is opened read-only.

## Execution amendments (registered BEFORE any campaign run; no results exist)

1. **Batch plan executed as micro 32 x accum 4 for EVERY arm** (base plan:
   micro 128 x accum 1). Reason: the dynamic arm's dense soft surrogate runs
   both recurrent stages 3x under autograd; its measured peak is 9.8 GB at
   micro 32 already (16 GB card). tokens/step (32,768), the effective batch
   (128 windows/step) and the exact window ORDER are all preserved (four
   sequential draws of 32 consume the same permutation slice), so CRN and
   the swept lr stay valid. Applied uniformly to both arms.
2. **Measured cost record** (fresh process per arm, 15 timed steps,
   `results/cost_report.json`): continue_control 0.6348 s/step (51.6k
   tok/s, 4.8 GB); dynamic_exit dense-soft training 1.6793 s/step (19.5k
   tok/s, 9.8 GB) = **+164% training-surrogate overhead** -- the honest
   dense-recurrence price, reported separately from inference. Hard
   inference forward (batch 32 x 256): all-halt 24.4 ms vs plain model
   21.1 ms (gate overhead only) vs forced-all-continue 46.9 ms; the call
   counters confirm halted samples execute zero extra stage passes.
   A 50M-token arm-seed is ~16 min (control) / ~43 min (dynamic); the
   2-arm x 3-seed campaign ~3 h.

## Non-goals

- No production (`evolutionai/`) change; promotion is a separate,
  deliberate decision after results.
- No cached token-by-token decode; no kernel tuning (costs are measured
  and reported, not optimized).
- No claim beyond this base, this budget, this corpus.
