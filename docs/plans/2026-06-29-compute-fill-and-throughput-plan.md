# Plan: Fill idle VRAM + cut heavy-run wall-time (2026-06-29)

The user observed two things on the heavy runs (A/B, QA, campaigns): they
leave most of the GPU idle (the direct A/B used 3.7 of 15.5 GB) and they
take ~2-3x longer than they should. The ask: a central system that
auto-manages VRAM to MAX usage for any heavy run, plus an option to fill
via a bigger MODEL instead of a bigger batch for more accurate results.

This plan is shaped by a measure-first diagnostic (advisor's discipline,
same as the Phase-0 probe work): **the two complaints have different root
causes and OPPOSITE fixes, so one "fill VRAM" system does not solve both.**

## Measured diagnosis (RTX 5060 Ti, the A/B's exact config)

`dim128 / 4 layers / batch 4 / seq_len 2048`, full-logits fp32 (the A/B
path):
```
build = 875 ms   train_step = 72 ms   val(4 batches) = 82 ms
val is 53% of per-step wall-time   peak = 3.72 GB / 15.5 GB
```
And `dim320 / 12L / batch 16` full-logits OOMs: the `(B*T, V=26112)`
logits tensor alone is several GB at seq_len 2048, so the A/B's
fp32-full-logits path canNOT scale batch/model to fill VRAM -- it OOMs
before it fills.

Conclusions:
1. **The 2-3x is val-every-step (53% of per-step), NOT idle VRAM.** A
   VRAM filler fixes none of it.
2. **Idle VRAM is real, but on a comparative A/B it cannot be filled
   cleanly:** raising micro-batch changes the gradient-noise regime (a
   confound that can flip which optimizer wins), and `accum_steps` is
   sequential so it does not raise peak VRAM at all. The only confound-
   free fill is a bigger MODEL -- which is SLOWER, and at seq_len 2048
   needs the fused-CE path to avoid the full-logits OOM.

## Three separate problems, three separate fixes

### Fix 1 -- A/B throughput (the real 2-3x). CHEAP, targeted.
Touch ONLY the A/B runner (`experiments/optimizer/2026-06-28-optimizer-ab/
code/run_optimizer_ab.py`):
- **Val every K steps, not every step.** The paired bootstrap needs
  paired observations, not one-per-train-step. Evaluate val every K
  (e.g. 8-16) and pair on those; the per-step train-loss delta is free
  and can fill the in-between (or just use the K-spaced val deltas with
  proportionally more steps). ~2x wall-time at equal statistical power.
- Trim the LR sweep (fewer grid points / shorter sweep) and the bootstrap
  N where they are over-provisioned.
- Expected: ~2-3x faster A/B at the same verdict quality. No VRAM change.

### Fix 2 -- Central auto-batch for SINGLE-CONFIG throughput runs.
A reusable runtime helper that fills VRAM via micro-batch for runs where
bigger batch is NOT a confound (one training run, the profiler, a growth
campaign):
- **Refactor the §10.b optimizer-aware resident probe out of
  `scripts/grow.py` into `evolutionai/runtime/` (owed refactor) as
  `fit_batch_plan(net, *, target_vram_gb, seq_len, optimizer_factory,
  perf_fast, amp_dtype) -> BatchPlan`.** It already does the right thing
  (real optimizer, resident two-step peak, binary search). Unify the
  three scattered copies (`scripts/find_max_batch.py`, `scripts/_reprobe`,
  `_probe_candidate_vram`) behind it.
- **Wire it into the finite list of heavy single-config entrypoints:**
  `scripts/grow.py` (already), `scripts/train.py`, the profiler. NOT a
  framework for hypothetical callers; NOT unit tests (they stay
  tiny/CPU).
- **Reproducibility (load-bearing):** auto-fit reads LIVE free VRAM, so a
  re-probe picks a different size on a different GPU / under desktop load
  -> non-reproducible. The helper must EMIT a concrete `BatchPlan` that
  the run PINS into its record/protocol; reproducible/comparative runs
  consume the pinned plan, never a live re-probe.

### Fix 3 -- Fidelity (bigger model) is a SEPARATE, slower experiment.
For "growing the model gives a more accurate A/B":
- This makes the A/B SLOWER, not faster -- it is a fidelity upgrade, not
  a throughput fix. Keep it separate from Fix 1.
- A dim ~320 (production-scale) A/B at a FIXED small micro-batch (so the
  noise regime is unchanged) needs the fused-CE path (or a reduced
  seq_len) to avoid the full-logits OOM at V=26112.
- **Do NOT overwrite the committed dim128 verdict.** Pre-register a NEW
  fidelity experiment and RECONCILE: if dim320 agrees with dim128 ->
  confidence; if it disagrees -> "the toy model mispredicted" is itself
  the finding. The dim128 result stays a valid, pre-registered, committed
  data point.

## Hard rule (bake into Fix 2's helper)
- **Comparative runs (A/B, ablation): NEVER auto-batch.** Fill via model
  size at a fixed micro-batch, or not at all. Auto-batch is for
  single-config throughput runs only.
- accum_steps does not raise peak VRAM (sequential) -> it is a
  token-budget knob, not a VRAM-fill knob.

## Sequencing
1. Fix 1 first (cheap, ~2-3x, unblocks faster A/B iteration immediately).
2. Fix 2 next (the central helper + 2-3 wirings) -- the durable "fill the
   GPU on throughput runs" system the user wants.
3. Fix 3 only if the user wants the dim320 fidelity re-check (separate
   pre-registered experiment, reconciled with dim128).

## Non-Goals
- A generic "auto-manage VRAM for any caller" framework (gold-plating).
- Auto-batching comparative runs (confound).
- Filling VRAM on unit tests (they stay tiny/CPU/fast).
- Overwriting the committed dim128 A/B verdict.

## Approval Boundary
Plan only. Fix 1 is a safe quick win; Fixes 2-3 await the user's pick.
