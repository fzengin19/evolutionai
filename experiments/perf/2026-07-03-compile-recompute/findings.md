# torch.compile + checkpoint recompute — findings (2026-07-03)

Protocol: protocol.md. Raw lines: results/arms.txt. Harness: exact base
net + SFNorMuon + bf16 + perf_fast, pinned micro_batch=30, seq 2048,
8 warmup / 20 timed steps, fresh process per arm, CRN seed.

## Results

| arm | config | steps/s | peak VRAM | verdict |
|-----|--------|---------|-----------|---------|
| A0 | engine as-is (fused CE + checkpointing) | 0.7324 | 3.65 GiB | reference |
| A1 | checkpointing OFF | INVALID | 14.47 GiB → OOM | activations do not fit at the pinned batch; recompute is NOT a removable tax |
| A2 | per-block compile, ckpt ON | INVALID | — | CheckpointError: recompute selected a different compiled graph (pytorch#166926) |
| A3 | A1+A2 | skipped | — | dominated by A1's OOM |
| A4 | whole-forward compile (ckpt inside compiled region as HOP) | 0.7389 | 3.47 GiB | WORKS, +0.9% — below the pre-registered >5% bar |
| A5 | per-block compile + #166926 lru workaround | INVALID | — | same CheckpointError; the mismatch is autocast/graph-variant, not lru ordering |

## Decision (per pre-registered rule)

**No promotion.** The only working compile composition (A4) gains 0.9%,
far under the 5% bar, while adding a 41 s compile warmup per process
start and a real mid-run risk surface (recompilation churn when growth
docks new blocks; checkpoint-HOP interactions). The elementwise fusions
that compile would normally win are ALREADY captured by the targeted
landings: FlexAttention (compiled block-sparse kernel), fused Mamba-2,
Liger fused lm_head+CE. P8 stays closed as "measured, not worth it at
this architecture"; re-measure only after a large architecture change.

Checkpointing stays ON: A1 proves the recompute buys the pinned batch
its VRAM headroom (3.65 vs 14.47 GiB) — it is load-bearing, not tax.

## VRAM note (resolved, not blocking launch)

A0 peaks at 3.65 GiB ALLOCATED while the live run reports 12–13.3 GiB
RESERVED (telemetry): the gap is allocator retention from the autofit
probe climb (spec probes up to micro_batch 256), not steady-state need.
The live run has NO gradient accumulation (tokens_per_step = 61440 =
30 x 2048), so micro_batch IS the total batch — raising it to "fill
VRAM" would change the optimization recipe (lr=0.01 was swept at this
batch), which is a deliberate spec decision, not a perf lever. Left
as-is.
