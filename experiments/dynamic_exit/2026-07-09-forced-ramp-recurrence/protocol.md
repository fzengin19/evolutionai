# Protocol: Forced Two-Pass Ramp on the Saturated Base Checkpoint

## Status

PRE-REGISTERED follow-up after the dynamic-exit experiment showed an inert
gate on seed 0. The prior result remains untouched. This experiment asks the
mechanistic question that must precede another halting-policy attempt:

> Does one additional shared-weight macro-stage pass improve validation loss
> when the model is gradually exposed to it without a gate or compute penalty?

## Starting point

- Parent checkpoint:
  `runs/base/main/checkpoints/ckpt_step_0000157204.pt`
- Parent SHA256:
  `eeb58ff2308d1691ca36ef8f852764581b9926b3d891afd75b707f88dea6f4f6`
- Parent step/tokens: 157,204 / 5,151,260,672
- Trainable parameters: 57,364,307
- The parent checkpoint and all previous experiment results are read-only.

## Mechanism

The same audited macro-stage partition is retained:

- stem: blocks `[0, 4)`, one pass
- stage A: blocks `[4, 8)`, two total passes
- stage B: blocks `[8, 12)`, two total passes
- synthesis: blocks `[12, 16)`, one pass

For each recurrent stage:

```text
y1 = stage(x)
y2 = stage(y1)
y  = y1 + alpha * (y2 - y1)
```

The same scalar `alpha` is used for the stage output and its recorded
per-block inputs, preserving downstream hyper-tap consistency.

- `alpha=0` at migration: logits and loss are bit-identical to the parent.
- `alpha` rises linearly from 0 to 1 over 500 effective optimizer steps.
- `alpha=1` thereafter: the second pass is fully active.
- There is no learned gate, no ponder penalty and no added trainable parameter.
- The second pass is always computed during this experiment. This is a
  utility test, not a compute-saving claim.

## Arms and comparison

The existing completed `continue_control` manifests from
`2026-07-08-saturated-macro-stages` are the paired baseline. The new arm is
`forced_ramp`, using the same parent, optimizer state, sampler seeds, batch
order, seq_len, precision and effective batch.

Primary screening horizon:

- approximately 20M tokens per seed, snapped to the existing paired-control
  evaluation point at 20,054,016 tokens
- sampler seed indices 0, 1 and 2
- evaluation every 5M tokens
- micro-batch 32 x accumulation 4

If the 20M result is positive for all paired seeds, the same checkpoints may
resume to 50M by rerunning with `--tokens 50e6`. No restart or result overwrite
is allowed.

## Primary verdict

At matched 20M tokens, forced recurrence is promising only if:

1. its validation-loss drop exceeds `continue_control` for all three paired
   sampler seeds;
2. no NaN/Inf or checkpoint/resume failure occurs;
3. the advantage is not confined to the temporary partial-ramp interval;
4. the measured training cost is reported honestly.

If fixed recurrence does not beat plain continuation, another dynamic-gate
attempt is parked. If it does, a later experiment may introduce a sigmoid
halting policy with a no-penalty exploration warmup.
