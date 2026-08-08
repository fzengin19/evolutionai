# Base hotspot profile — findings (2026-07-03)

## Context

After landing the perf plan's sync fixes (P2-P7 + loss deferral), the
real run's steady steps/sec stayed ~0.38 (measured via the run's own
telemetry at steps 50/100/150, micro_batch 30, seq 2048). GPU util was
100% — the time was in kernels, not host stalls. `code/profile_step.py`
builds the exact base net + SFNorMuon + bf16 + perf_fast and profiles 5
real steps.

## Result (results/hotspot_table.txt)

Top offenders per 5 steps (13.0 s self-CUDA total):

| cost | source |
|---|---|
| copy_ 3.40 s (26%) + DtoD 0.72 s | elementwise/copy traffic (part of it: dense-attention mask broadcast + checkpoint_blocks recompute) |
| mul 2.86 s (22%) | elementwise storm |
| bmm 0.96 s @ 4 ms ×240 | dense (2048×2048) attention matmuls |
| softmax 0.79 s @ 13 ms ×60 (fp32) + bwd 1.15 s | dense masked softmax |
| masked_fill 0.64 s @ 7 ms ×90 | -inf masking of full score tensor |
| SFNorMuon step 0.41 s (3.1%) | healthy |
| Mamba2 fused bwd 0.34 s (2.6%) | healthy |

Diagnosis: **SparseAttention's hand-rolled dense path (matmul →
masked_fill(-inf) → fp32 softmax → matmul) ate ~40% of the step** across
6 base layers. Mamba-2 fused and the optimizer are NOT bottlenecks.

## Fix applied

`SparseAttention._attend` now calls `F.scaled_dot_product_attention`
with the (cached) bool `attn_mask` and explicit `scale=` — one fused
masked-softmax kernel (memory-efficient backend; flash is excluded by
the arbitrary mask). Numerical parity locked by
`test_sdpa_path_matches_dense_reference` (CPU fp32 tight + CUDA).

## Measured outcome (same net, same pinned micro_batch 30, same spec)

- before (live run telemetry, steady): **0.376 steps/s** (~23.1k tok/s)
- after (20 timed steps, warmup excluded): **0.662 steps/s** (~40.7k tok/s)
- **1.76×**; 20B-token ETA ~10 days → ~5.7 days.

## Next candidates (not applied)

1. Remaining copy_/mul traffic — a chunk is `checkpoint_blocks=True`
   recompute (VRAM-for-compute trade baked into perf_fast); revisiting
   it is a deliberate spec decision, not a hot fix.
2. `torch.compile` remains postponed per the perf plan (P8).

## Addendum: FlexAttention (same day)

SDPA still computes the FULL (T, T) score work (fused, but dense).
`torch.nn.attention.flex_attention` with a `create_block_mask` of the
same window+anchor pattern skips masked blocks entirely:

- attention op alone: 13.7 ms -> 2.0 ms (6.9x), parity ~1.5e-6
- whole step: 0.662 -> **0.734 steps/s** (~45.1k tok/s)
- total vs pre-plan baseline: **1.95×**; ETA ~5.2 days.

FlashAttention-2 (the library) was considered and rejected: it cannot
express the anchor columns (only pure sliding window) and needs an
sm_120 source build. FlexAttention is built into torch, triton-backed
(same stack as the working fused Mamba-2), and keeps the exact mask.
