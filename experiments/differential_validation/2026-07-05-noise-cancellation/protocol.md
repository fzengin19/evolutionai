# W1 binding gate -- differential noise-cancellation + stability (2026-07-05)

Purpose: the base redesign plan makes differential attention a BINDING
decision -- L4/L8/L12 of the frozen base become differential ONLY IF real
subtractive differential demonstrably (a) cancels attention noise / beats
softmax at retrieval, and (b) trains stably. Unit tests prove the math;
this proves the behaviour. If either fails, the plan falls back to softmax
at L4/L8/L12 and differential stays a growth-time challenger.

This is an experiment (outside the evolutionai package). It imports the
REAL axes (`DifferentialAttention`, `SoftmaxAttention`, `RoPEPosition`) so
it validates the shipped implementation, not a restatement.

## Task -- associative recall with distractor noise

A tiny model must copy the value bound to a queried key out of a context
padded with irrelevant FILLER tokens (the noise). More filler = more
attention noise = the regime where differential should pull ahead.

- key vocab, value vocab, filler vocab (disjoint id ranges), + a QUERY marker.
- sequence: K (key, value) fact-pairs placed at random positions; every
  other position is a random filler token; the final two positions are
  [QUERY, key_j]; the target at the last position is value_j.
- loss/accuracy are measured ONLY at the final position (the retrieval).
- noise swept via filler density (fraction of non-fact positions).

## Arms (paired -- identical seed, data, size, budget)

- `softmax`   : SoftmaxAttention
- `differential` : DifferentialAttention (real subtractive form)
Same tiny model otherwise: RoPE, RMSNorm pre-norm, SwiGLU-ish FFN, 2 layers,
dim 128, head_dim 64, 2 heads. Same optimizer, steps, batches (CRN).

## Verdicts

- Noise-cancellation: differential retrieval accuracy >= softmax at the
  same noise, and the GAP grows with noise (the DiffTransformer claim).
- Stability: differential loss curve has no NaN/Inf and no spike beyond
  softmax's envelope over the run.

## Files

- code/run_retrieval.py  -- task + tiny model + train/eval, both arms
- results/*.json         -- per-arm accuracy vs noise + loss trace
- findings.md            -- verdict + go/no-go for base inclusion
