# Scale-1 micro-batch 1536 learning-rate sanity check

## Purpose

Check whether the direct-tied scale-1 network can execute a short, stable
training segment at micro-batch 1536 and identify a sensible initial learning
rate for a later long base run. This is a preflight, not a model-selection
experiment and not a substitute for the frozen scale-1 base run.

## Fixed conditions

- Architecture: resolved numeric scale `1` direct-tied profile.
- Batch plan: micro-batch `1536`, accumulation `1`, sequence length inherited
  from the resolved spec (`256`).
- Optimizer, precision, data manifest, seed, and fixed validation stream:
  inherited from the resolved scale-1 base spec.
- Each arm starts from a fresh model and fresh deterministic corpus sampler.
- Every arm runs exactly 200 optimizer steps. Validation is measured at steps
  0, 50, 100, 150, and 200 using the same fixed validation stream.
- No checkpoints are written. Outputs live only under this experiment.

## Arms

1. `lr = 0.005`
2. `lr = 0.01`

`0.02` is excluded because the earlier, smaller-batch eta sweep already
diverged there. That result is a screening observation only; it is not treated
as evidence that either arm will work at micro-batch 1536.

## Validity gates

An arm is invalid when CUDA runs out of memory, an optimizer step fails, a
non-finite value appears, or fewer than 200 steps complete. A valid arm must
also finish with a finite validation loss. The script records the first train
batch digest, validation curve, elapsed time, and peak reserved CUDA memory.

## Interpretation

The comparison can reject an unsafe learning rate and establish whether this
large micro-batch is mechanically usable. It cannot establish final long-run
quality, saturation behavior, or a production learning rate. Changing the
long-run scale-1 spec still requires an explicit user decision after results.
