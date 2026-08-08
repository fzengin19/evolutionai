# Protocol: Adaptive BP Refinement on the Saturated Base Checkpoint

## Status

PRE-REGISTERED before any result exists. Infrastructure-and-tests task only:
the long GPU run is NOT launched by the agent; the user launches it after
reviewing this infrastructure. This experiment must not conflict with any
currently running GPU job.

## Research question (one sentence)

When the saturated 57.36M base model is given a zero-shock adaptive BP
refinement (no capacity change in the trunk) and trained for a short
continuation, does validation loss start falling again meaningfully faster
than under plain continued training?

## Why this is the right test (paradigm alignment)

Per the project's core principle, a function-preserving addition is provably
no worse at step 0; the question is never "can it help" but "does THIS
mechanism pay on THIS saturated base within a fixed token budget". The honest
baseline is therefore not "loss went down" -- continued training alone also
moves loss. BP must beat `continue_control` given the SAME checkpoint, SAME
tokens, SAME order.

## The audited starting point (from the file, not assumed)

See `results/checkpoint_audit.json` (code/checkpoint_audit.py, read-only):

- checkpoint: `runs/base/main/checkpoints/ckpt_step_0000157204.pt`
- SHA256 `eeb58ff2308d1691ca36ef8f852764581b9926b3d891afd75b707f88dea6f4f6`
- step 157,204; consumed tokens 5,151,260,672; trainable params 57,364,307
  (net_state numel 57,364,355 incl. non-trainable mask buffers)
- arch: 16 hybrid blocks; attention kinds
  `[sparse, mamba2, sparse, mamba2, softmax, mamba2, sparse, mamba2, softmax,
  mamba2, sparse, mamba2, softmax, mamba2, sparse, softmax]`
- regimen at the last step: dim 448, 7 heads x head_dim 64, qk_norm, swiglu
  ffn_mult 3, factorized embedding rank 320, vocab 26,112, seq_len 256,
  micro_batch 128, accum 1, optimizer `sf_normuon` (schedule-free; lr 0.01,
  wd 0.05), bf16 autocast, optimizer state + sampler state + RNG states all
  present in the checkpoint
- frozen validation stream recorded IN the checkpoint: 40 batches x 8 x
  seq 256 with fixed window starts -- every arm evaluates on exactly this
- saturation evidence: val_history plateau (155k->157k steps: 3.25483 ->
  3.25503; last-quarter best improvement 0.0087 over ~1.3B tokens)

## Arms

1. `continue_control` (MANDATORY baseline): resume the checkpoint with ZERO
   architectural change, identical regimen. Measures the natural effect of
   extra tokens on a saturated model.
2. `bp_adaptive_t4`: the adaptive mechanism validated in
   `experiments/attention_refinement/2026-07-09-bp-one-step/` ported to the
   mature model. Content-gated multi-hop refinement, `gate =
   tanh(zero-init proj(x))` per token/head/hop, max 4 hops over the SAME
   attention weights (`out = W V + sum_t gate_t * W^{t+1} V`). Attached ONLY
   to the plain-softmax attention blocks **4, 8, 12, 15**. Skipped (reported,
   not wrapped): sparse-flex blocks 0, 2, 6, 10, 14 (their attention matrix
   is never materialized by the flex kernel) and mamba2 blocks 1, 3, 5, 7, 9,
   11, 13 (no attention matrix exists). Gate zero-init => step-0 logits/loss
   BIT-IDENTICAL to the checkpoint (unit-tested).
3. `width_control` (built + verified, NOT run in the first campaign unless
   the user explicitly asks): function-preserving FFN widening -- new SwiGLU
   up/gate channels with small random init, down-projection columns
   ZERO-initialized => step-0 output unchanged (unit-tested). Channel count
   calibrated so its measured extra step cost is within ~10% of
   bp_adaptive_t4's measured extra step cost.

First long campaign: `continue_control` + `bp_adaptive_t4` only.

## Fair training regimen

- Same corpus (`data/data.bin`), tokenizer, seq_len 256, micro_batch 128,
  accum 1, bf16 autocast, `sf_normuon` optimizer, and (schedule-free) LR
  state as the base run. No new data distribution is invented.
- CRN: all arms consume the SAME minibatch sequence per sampler seed
  (deterministic batch plan generated once per seed, shared).
- The base optimizer state is loaded IN FULL for all pre-existing params.
  New BP/width params get deterministically-initialized fresh optimizer
  state in their own param group (1D params wd=0 per the standing reviewer
  fix); creation order is fixed and logged.
- Default horizon: 50M tokens per arm; sampler seeds: 3 paired seeds by
  default, count adjustable from the CLI.
- Eval on the checkpoint's frozen val stream at step-0 and every 5M tokens.
- Equal-token comparison is PRIMARY; equal-wall-clock curves are reported
  separately (loss vs tokens AND loss vs seconds).

## Metrics (per arm, per seed)

- initial/end-of-horizon val loss; loss drop relative to the checkpoint
- per-seed paired loss delta vs `continue_control`
- train-loss AUC; early/late train-loss slope
- hard-subset val loss (fixed hardest-20% unigram-surprisal windows of
  dev.bin, one shared plan)
- tokens/sec, wall time, peak VRAM, NaN/Inf count
- per-layer gate mean/std; usage share of hops 1..4
- refinement ratio; correlation between per-window difficulty and per-window
  mean gate (does the model hop MORE on hard text?)
- true total params, added params, estimated extra FLOPs, measured step time

## Pre-registered verdict rule

`bp_adaptive_t4` succeeds ONLY if its (val loss drop at matched tokens)
exceeds `continue_control`'s, sign-consistent across ALL sampler seeds, with
the paired bootstrap CI reported. "Loss went down" alone is NOT success.
Explicitly: gates open but delta ~0 => "mechanism is used but does not pay"
=> PARK as a negative result. Ties are pre-authorized. No escalation of
tokens/steps/lr to manufacture a win. A hard-subset-only or slope-only edge
is flagged for human review, never auto-promoted.

## Mandatory tests (all must pass before any long run)

1. strict checkpoint load; byte-for-byte equality of every pre-existing
   weight after arm construction (all three arms)
2. bp gate=0: logits and loss parity with the unmodified checkpoint
3. width_control step-0 logits/loss parity
4. causal future-token leak test on wrapped blocks (gates forced ON)
5. bp gate gradient liveness at the zero-init point
6. optimizer state preservation: loaded state tensors identical for all
   pre-existing params after registration of new groups
7. CRN: identical batch tensors reach every arm, in order
8. atomic progress/checkpoint writes; kill-mid-write then resume test
9. param/FLOP/measured-cost report per arm
10. CPU `py_compile` on all experiment files + bounded CPU-runnable tests

## Durability

- Atomic (tmp + rename) progress manifest at every eval point.
- Each arm resumes independently from its own last manifest+checkpoint.
- A torn last write or an interrupted arm restarts safely.
- The original checkpoint and existing experiment results are never
  modified; all arms start from the same read-only checkpoint file.

## Execution amendments (registered BEFORE any campaign run; no results exist)

1. **Batch plan executed as micro 64 x accum 2 for EVERY arm** (base plan:
   micro 128 x accum 1). Reason, measured: the hop branch's explicit attention
   weights OOM the 16 GB card at micro 128 (the base alone peaks ~14.5 GB).
   tokens/step (32,768), the effective batch (128 windows/step) and the exact
   window ORDER are all preserved (two sequential draws of 64 consume the same
   permutation slice), so CRN and the swept lr stay valid. Applied uniformly.
2. **width_control calibration resolved by FLOP-match, not time-match.** Clean
   fresh-process measurements (results/cost_report.json): bp's overhead is
   kernel-bound (+59.6 ms/step, +10.4%), while FFN channels are nearly free in
   wall-time (FLOP-matched 128/layer: +15.4 ms). The protocol's preferred
   "within 10% of bp's measured extra step time" is unachievable on this
   hardware without absurd channel counts, so the control gets the hop
   branch's dense-matmul MAC budget spent on width (+2,752,512 params) --
   GENEROUS to the control, i.e. conservative against the mechanism.
   (An early +391 ms width reading was a measurement artifact: dynamo's
   recompile-limit pushes later arms of a shared process to eager; the cost
   report now measures each arm in a fresh subprocess.)
3. **Measured cost record** (fresh-process, 30 timed steps each, micro 64):
   continue_control 0.5704 s/step (57.5k tok/s, 7.7 GB); bp_adaptive_t4
   0.630 s/step (+50,288 params, 8.7 GB); width_control 0.5858 s/step. A
   50M-token arm-seed is ~15-17 min; the 2-arm x 3-seed campaign ~1.6 h.

## Non-goals

- Not a growth-method search; a single mechanism retrofit test.
- No kernel optimization; costs are measured and reported, not tuned.
- No claim beyond this base, this budget, this corpus.
