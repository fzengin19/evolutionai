# torch.compile + checkpoint recompute — measurement protocol (2026-07-03)

Phase A of docs/plans/2026-07-03-external-tech-review.md. The two
remaining documented speed levers after the FlexAttention landing
(0.734 steps/s, 1.95x total):

1. `checkpoint_blocks=True` (baked into perf_fast) trades a full
   block-recompute during backward for activation VRAM. The hotspot
   table shows copy_/mul elementwise traffic at ~48% of self-CUDA time;
   part of it is this recompute. 16 GB card, batch pinned at
   micro_batch=30 — if activations fit, the recompute is pure tax.
2. Per-block `torch.compile` (plan P8, engine stub
   `evolutionai/runtime/compile.py`) fuses the elementwise storm.

## Arms (each a fresh process; identical seed, data stream, batch plan)

- A0 — current engine behaviour (perf_fast fused-CE + checkpointing).
- A1 — checkpointing OFF (instance-level forward override; engine
  untouched).
- A2 — per-block compile, checkpointing ON. Compile is applied as
  `blk.forward = torch.compile(blk.forward)` so class identity
  (MaskedBlock isinstance dispatch in `_compute_base_taps`) survives.
- A3 — A1 + A2.

Harness: exact base net (`build_base_network(BASE_RUN_SPEC)`), SFNorMuon,
bf16 autocast, real `TrainLoopImpl.run_segment`, random-token corpus
(CRN: same seed => byte-identical batch stream in every arm),
micro_batch 30, seq 2048. 8 warmup steps (covers compile), then
`reset_peak_memory_stats` + 20 timed steps + synchronize.

Metrics per arm: steps/s, tok/s, peak VRAM (GiB), warmup wall time
(compile cost), and any runtime failure verbatim.

## Decision rule (pre-registered)

- An arm must beat A0 by >5% steps/s AND keep peak VRAM under 15 GiB
  at the pinned batch to be promoted (we never shrink the batch to buy
  compile).
- Winner enters the engine as ONE deliberate change (no flags):
  checkpoint decision in the perf_fast path and/or a real
  `runtime/compile.py:compile_block` wired in the composition root.
- No arm qualifies => close as "measured, not worth it"; findings stay.
