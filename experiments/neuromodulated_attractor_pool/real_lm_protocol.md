# Protocol: Two-Arm Predictive Attractor Memory LM Probe

## Goal

V12 showed that fixed random feedback alignment is not a viable motor for
autonomous recurrent pools. This follow-up strips away the extra branches and
asks one direct question:

**Does one active predictive attractor memory branch improve noisy continuation
in a real language model compared with the same decoder using only softmax
attention?**

This is not a no-backprop experiment. It is the simplest utility gate for the
mechanism itself. If the mechanism cannot help under normal gradient training,
it should not be promoted into a harder local-plasticity variant.

## Arms

Only two arms are valid:

1. `softmax`
   - Standard small pre-norm decoder with causal self-attention.
2. `attractor_memory`
   - Same decoder.
   - One final-block slow predictive attractor side branch.
   - Chunked hidden drive.
   - GRU slow state over chunks.
   - Local next-chunk auxiliary prediction loss.
   - Active residual gate initialized at `--attractor-gate` default `0.10`.

There is deliberately no widened softmax control, no near-closed safety gate,
and no external ramp. This file measures the raw idea against its plain
baseline.

## Task

The benchmark uses the project token corpus:

- Train: `data/data.bin`
- Validation: `data/dev.bin`
- Default context: 512 tokens
- Default corruption: second half of the input is randomly corrupted with
  probability `0.25`; next-token targets remain clean.

Both arms receive the same deterministic train and validation windows and the
same corruption seeds. The primary metric is `final_noisy_tail_loss`, because
the branch is supposed to stabilize a damaged continuation stream. Clean-tail
loss is recorded as a secondary metric to make sure the mechanism is not merely
trading clean modelling quality for denoising behavior.

## Run Commands

Fast preflight:

```bash
cd /home/cachyos/projects/evolutionai
PYTHONUNBUFFERED=1 /home/cachyos/.venvs/evolutionai-mamba/bin/python -u \
  experiments/neuromodulated_attractor_pool/code/real_lm_benchmark.py \
  --preflight \
  --require-cuda
```

Single-seed direct pass:

```bash
cd /home/cachyos/projects/evolutionai
PYTHONUNBUFFERED=1 /home/cachyos/.venvs/evolutionai-mamba/bin/python -u \
  experiments/neuromodulated_attractor_pool/code/real_lm_benchmark.py \
  --require-cuda \
  --seeds 42 \
  --steps 600 \
  --seq-len 512 \
  --batch 16 \
  --micro-batch 4 \
  --tail-noise-prob 0.25
```

Three-seed confirmation:

```bash
cd /home/cachyos/projects/evolutionai
PYTHONUNBUFFERED=1 /home/cachyos/.venvs/evolutionai-mamba/bin/python -u \
  experiments/neuromodulated_attractor_pool/code/real_lm_benchmark.py \
  --require-cuda \
  --seeds 42-44 \
  --steps 1200 \
  --seq-len 512 \
  --batch 16 \
  --micro-batch 4 \
  --tail-noise-prob 0.25
```

Optional harder document-internal pass:

```bash
cd /home/cachyos/projects/evolutionai
PYTHONUNBUFFERED=1 /home/cachyos/.venvs/evolutionai-mamba/bin/python -u \
  experiments/neuromodulated_attractor_pool/code/real_lm_benchmark.py \
  --require-cuda \
  --window-mode longdoc \
  --seeds 42-44 \
  --steps 2000 \
  --seq-len 1024 \
  --batch 8 \
  --micro-batch 2 \
  --tail-noise-prob 0.25 \
  --train-pool-size 200000 \
  --val-pool-size 20000
```

## Decision Rule

Keep the idea alive only if `attractor_memory` beats `softmax` on mean
`final_noisy_tail_loss` without a severe clean-tail loss regression or an
unacceptable throughput collapse.

If it loses on noisy-tail loss, park the idea. If it only wins under a much
higher gate or much higher auxiliary weight, record that as a separate
mechanism, not as evidence for the current raw branch.
