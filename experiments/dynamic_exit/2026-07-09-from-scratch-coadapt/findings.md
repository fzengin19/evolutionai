# Findings -- from-scratch co-adaptive exit (PARKED, negative)

## Verdict

**FAILED / PARKED.** Trained from scratch with zero compute penalty during
the whole observed window, the co-adaptive continue gates collapsed to
exactly-off within the first 1,000 steps, and the forced-exploration
recurrence actively damaged the trunk: at the matched step-2000 eval the
arm was 0.054 nats BEHIND the historical control. The user stopped the run
early (STOP sentinel) at step 2,440 of the 20,000-step target; per the
pre-registered rule this is recorded as a negative result for the
"gates open on their own when co-trained" hypothesis.

## Run record

- Launched from the dashboard 2026-07-09 11:32 (run id
  `experiments/dynamic-exit-from-scratch-coadapt`, isolated run dir;
  the historical control `base/main-backup-57m-5b-train` was never touched).
- Stopped by user via STOP sentinel at step 2,440 (~80.0M tokens, ~37 min);
  closing checkpoint `ckpt_step_0000002440.pt` written.
- Raw run telemetry preserved at `results/telemetry.jsonl`.
- Spec: the 57.36M base twin (dim 448, 16 blocks, seq 256, sf_normuon,
  lr 0.01, torch_seed 42 -- identical data order to the historical run) plus
  two SmoothContinueGates (+898 params, expected 57,365,205 -- matched).
  micro_batch 64 x accum 2 (same 32,768 tokens/step as the control).
- Schedule under test: gate probability initialized at 0.10; exploration
  floor 0.20 decaying linearly to 0 at step 2,000; ponder penalty 0 until
  step 2,000, ramping to 0.001 by step 5,000. The observed window
  (steps 0..2,440) is therefore almost entirely penalty-free.

## Measurements (paired against the historical control at matched steps)

| step | arm val loss | control val loss | delta (arm - control) |
|-----:|-------------:|-----------------:|----------------------:|
| 1000 | 4.4632 | 4.4694 | -0.0062 (arm ahead) |
| 2000 | 4.1477 | 4.0937 | +0.0540 (arm BEHIND) |

Gate state (soft path; `hard_continue_frac` was 0.0 at every eval):

| step | stage A gate mean | stage B gate mean | exploration floor |
|-----:|------------------:|------------------:|------------------:|
| 1000 | 1.6e-15 | 2.7e-08 | 0.10 |
| 2000 | 1.5e-24 | 7.2e-06 | 0.00 |

Cost: 1.12 steps/s vs 1.57 steps/s for the plain base at the same
tokens/step (~29% slower training from the dense soft surrogate);
10.7 GB VRAM reserved.

## Interpretation

1. **The model chose not to recur, with no penalty pushing it.** All
   recurrence observed came from the forced exploration floor; the learned
   gate probability went from 0.10 to numerically zero (1e-15 .. 1e-24)
   inside 1,000 steps, on cross-entropy gradient alone. An extra pass
   through the same blocks does not reduce CE in this regime, so any gate
   that is free to close closes.
2. **The step-1000 advantage was the floor's extra compute, not the
   mechanism.** It flipped to a 0.054 deficit exactly when the floor
   decayed to zero: the trunk had adapted to blended second-pass inputs
   during steps 0..2,000 and lost that support, i.e. forced exploration
   polluted early trunk training instead of teaching the gates value.
3. **No path to recovery remained.** From step 2,000 the ponder penalty
   only grows, and it can only push gates further shut; with gates at
   1e-24 the spontaneous-opening hypothesis was already falsified, so
   running the remaining 17,560 steps (~4.5 h at a 29% step-time premium)
   would only have confirmed a foregone conclusion.

## Relation to the other dynamic-exit arms

Third consecutive shut-gate outcome on this axis: saturated macro-stages
(gates inert on a saturated checkpoint), forced-ramp recurrence (parked --
forcing recurrence hurt), and now from-scratch co-adaptation (gates close
even when penalty-free and trained alongside the trunk from step 0).
The consistent picture is that same-weight recurrent re-application of
these blocks carries no CE payoff at this scale, independent of when the
gates are introduced. Any future attempt on this axis should change WHAT
the extra pass computes (e.g. distinct per-pass adapter parameters or a
different target for the second pass), not merely when/how gating is
trained.
