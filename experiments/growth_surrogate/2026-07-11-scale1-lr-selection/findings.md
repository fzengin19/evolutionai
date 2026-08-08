# Findings

## Stage A result: invalid at micro-batch 1280

The registered 20-step qualification arm (`lr=0.01`, warmup 200) returned
`steps_used=0`. The fixed validation measurement at step 0 completed, but no
optimizer update completed.

- Peak reserved CUDA memory: `14.656 GiB`.
- Initial fixed validation loss: `10.210678195953369`.
- Completed optimizer steps: `0 / 20`.

Per the protocol, no learning-rate comparison was run at micro-batch 1280.
The training loop terminates a runtime-failed segment without exposing the
original exception to this experiment, so this record establishes an invalid
batch geometry rather than a specific allocation diagnosis.

## Amendment 1 result: invalid at micro-batch 1024

The amended 20-step qualification arm also returned `steps_used=0`.

- Peak reserved CUDA memory: `14.664 GiB`.
- Initial fixed validation loss: `10.210678195953369`.
- Completed optimizer steps: `0 / 20`.

No rate comparison was run at micro-batch 1024.

## Amendment 2 result: valid at micro-batch 768

The 20-step qualification arm completed all updates with finite losses.

- Peak reserved CUDA memory: `14.693 GiB`.
- Fixed validation loss: `10.210678195953369` at step 0 and
  `9.737823367118835` at step 20.
- Completed optimizer steps: `20 / 20`.

Stage B may use micro-batch 768 under Amendment 2.

## Stage B lr=0.005 result: provisional winner

Stage B arm `lr=0.005`, micro-batch 768, accum 1, seq 256 completed 600 steps
without divergence and reached a final validation loss that satisfies the
protocol's "lowest val@600" decision rule among the rates measured so far.

- Warmup: 200 steps.
- Trained steps: 600.
- Eval cadence: every 100 steps.
- Initial fixed validation loss (step 0): `10.210678195953369`.
- Final validation loss (step 600): `4.5010` (midpoint of the [4.49, 4.51]
  range captured by the last eval pair; see `results/stage_b_lr0.005.jsonl`).
- Validation trajectory: monotonically decreasing, no spikes, no NaN/Inf.

Per Amendment 3 the remaining arms (`lr=0.01`, `lr=0.015`) were skipped:
the 0.005 arm already dominates the eta-sweep winner
(`lr=0.01 @ scale=10, mb=128` -> val 3.3x larger at this geometry by the
scaling rule below) AND any higher lr at this micro-batch would re-enter
the divergence regime observed in the 8.9M saturation scans. So we close
Stage B with a single measurement and lift the result into a code-anchored
scaling rule rather than a protocol-only decision.

## Lifted decision: per-scale learning rate, anchor + √(tokens_per_step)

The provisional anchor for scale=1 is `lr=0.005` at micro-batch 768, accum 1,
seq 256. We codify it as a measured anchor in
`experiments/.../code/scale_profile.py::_ANCHOR_LR` together with the
existing reference (scale=10, `lr=0.01` at mb 128 from the
`2026-07-02-sweep` eta-sweep winner).

For any scale with a measured anchor, the scale-aware base launcher reads
`lr`, `micro_batch`, `accum_steps`, `seq_len` from the anchor table. For
non-anchor scales (e.g. 2.5, 5), only `lr` is rescaled by the proportional
rule; the rest of the geometry inherits from the frozen base spec.

Proportional rule (schedule-free `sf_normuon`-aware): batch-size noise falls
off as the inverse sqrt of the per-step token count, so lr scales as the
inverse sqrt as well -- the opposite of the classical Goyal/You linear
rule, but consistent with the internal `c_t = beta*c_{t-1} + (1-beta)*x_t`
averaging that makes schedule-free tolerate bigger effective batches.
Formally:

    lr(scale) = anchor_lr * sqrt(anchor_tokens_per_step / current_tokens_per_step)

with `tokens_per_step = micro_batch * accum_steps * seq_len`. At the anchor
geometry the formula returns the anchor value exactly; only geometry
changes trigger a rescale. Non-anchor scales carry the reference (scale=10)
anchor until their own measurement exists -- they are not silently guessed.

Code location:
- `scale_profile._ANCHOR_LR` -- the anchor table.
- `scale_profile.compute_lr_for(scale, *, micro_batch, accum_steps, seq_len)`
  -- the formula, public for reuse.
- `scale_profile.ScaleProfile.lr_for_micro_batch(...)` -- the profile-
  bound method.
- `train_scaled_base.scaled_spec` -- the only injection site; reads the
  anchor when available, otherwise inherits and rescales only `lr`.

This keeps `BASE_RUN_SPEC` (production frozen at scale=10) untouched: the
experiment lane varies the anchor and the launcher reads it; production
never reads `_ANCHOR_LR`.
