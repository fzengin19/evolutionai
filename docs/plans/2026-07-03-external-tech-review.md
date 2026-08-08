# External optimization tech review — integrate-or-reject plan (2026-07-03)

Context: an external AI research dump proposed 7 technologies before the
long base run. This plan evaluates each against OUR measured reality:
RTX 5060 Ti (consumer Blackwell, sm_120, 16 GB), torch 2.12.0+cu130,
bf16, 38M hybrid base (dim 320 / 14L), micro_batch 30, seq 2048,
FlexAttention block-sparse already landed (commit 380b0b6, total 1.95x,
0.734 steps/s), mamba-ssm fused built from source for sm_120.

Governing rules: No Knob Creep (adoption = deliberate spec commit, never
a flag), single base (no variants), quality A/Bs live in `experiments/`,
GPU-measured evidence before any promotion.

## Verdict table

| # | Proposal | Verdict | One-line reason |
|---|----------|---------|-----------------|
| 1 | FlashAttention-4 | REJECT | Datacenter-only (H100/B200); sm_120 unsupported (Dao-AILab/flash-attention#1987); cannot express our anchor columns; attention is already 2.0 ms (<5% of step) — Amdahl says even infinite speedup buys ~nothing |
| 2 | SDPA orchestrator | ALREADY DONE+SURPASSED | CPU path uses SDPA; CUDA path uses FlexAttention block-sparse, which SKIPS masked blocks instead of fusing over them (6.9x over SDPA measured) |
| 3 | ModelOpt / Puzzletron | REJECT (idea noted) | Deployment-time pruning/NAS/quant for inference; injecting an external NAS contradicts our own function-preserving growth research; kept only as inspiration for a future pruning mutation operator |
| 4 | FP8 / Transformer Engine | DEFER (scale-gated) | sm_120 has 2nd-gen FP8 hardware, but TE software support on consumer Blackwell is immature AND our GEMMs (dim 320) are far too small to be tensor-core-bound — measured hotspots are recompute + elementwise traffic, not matmul. Revisit when growth reaches dims where GEMM dominates |
| 5 | torch.compile (AOTInductor) | ACCEPT — Phase A | The one genuinely compatible item; was already our P8 backlog. Elementwise storm (mul 22% + copy_ 26%) is exactly what Inductor fusion eats |
| 6 | 2:4 structured sparsity | REJECT (idea noted) | Requires zeroing 50% of weights — capacity destruction on an already capacity-limited 38M model whose whole paradigm is GROWING capacity; real-world training speedups are 1.1–1.3x on huge matmuls (ViT-L/SAM), our 320-dim GEMMs are below the size where cuSPARSELt beats dense. Noted as a possible future prune-mutation operator only |
| 7 | NVFP4 4-bit training | DEFER (scale-gated) | NVIDIA's own recipe (arXiv, validated on a 12B hybrid at 10T tokens — 300x our size) needs ~16% of layers kept in BF16, Hadamard on Wgrad, 2D weight scaling, stochastic rounding — engineered to tame 4-bit noise on LARGE models. At 38M the quantization noise-to-signal is far worse and the GEMMs too small to pay. TE NVFP4 recipe exists (TransformerEngine#2177) but targets datacenter; sm_120 training support unproven. Revisit at large-growth scale |
| 8 | Mamba-3 (user addition) | TEST — Phase B | Real ICLR 2026 paper; official kernels merged into state-spaces/mamba (`modules/mamba3.py`, source-build only — which is already how we build for sm_120); +0.6–1.8 pts at 1.5B, 2x smaller states. Quality at 38M unknown → decisive A/B before any base change |

## Phase A — torch.compile + checkpoint_blocks measurement (perf)

> STATUS 2026-07-03: MEASURED AND CLOSED, no promotion. Experiment:
> `experiments/perf/2026-07-03-compile-recompute/`. A1 (checkpointing
> off) OOMs at the pinned batch — the recompute is load-bearing, not
> tax. Per-block compile is incompatible with checkpoint-outside-compile
> (pytorch#166926, workaround ineffective). The only working
> composition, whole-forward compile with checkpoint inside (A4), gains
> +0.9% — below the pre-registered 5% bar; rejected (compile warmup +
> growth-recompilation risk not paid for). Phase B cancelled by user
> decision (Mamba-2 stays; no extra A/B before the long run).

Goal: convert the two documented remaining speed levers into a measured
GO/NO-GO. No engine changes until measured.

1. Experiment `experiments/perf/2026-07-03-compile-recompute/` reusing
   `profile_step.py`'s exact-net harness. Arms (same pinned
   micro_batch=30, 20 timed steps each):
   - A0 baseline: current (0.734 steps/s).
   - A1 `checkpoint_blocks=False`: pay VRAM, skip recompute (copy_/mul
     traffic is partly recompute). Record peak VRAM; 16 GB budget with
     the fill-VRAM mandate — if it fits, recompute was pure tax.
   - A2 regional `torch.compile` on block modules (NOT the whole net —
     mamba fused custom ops and the flex call are already compiled/
     opaque; whole-graph compile risks graph-break churn).
   - A3 = A1 + A2 combined.
2. Winner promotion = ONE spec commit (perf_fast semantics or BaseRunSpec
   change), byte-locked by tests. No flags.
3. If A1 raises VRAM beyond budget at micro_batch 30, reject A1 — batch
   is pinned by the autofit plan; we do not shrink batch to buy compile.

Exit: measured steps/s table in findings.md; engine change only on a
clear win (>5%), else close as "measured, not worth it".

## Phase B — Mamba-3 vs Mamba-2 quality A/B (gates the base choice)

1. Rebuild latest state-spaces/mamba from source in a THROWAWAY clone of
   the isolated venv recipe (gcc-15, TORCH_CUDA_ARCH_LIST=12.0,
   --no-build-isolation) — do NOT touch ~/.venvs/evolutionai-mamba until
   Mamba-3 is proven. Preflight: tiny CUDA forward of the Mamba3 module
   (training path is Triton; the CuTe-DSL decode path is
   inference-only and irrelevant to training).
2. Experiment `experiments/quality/2026-07-03-mamba3-vs-mamba2/` with the
   ab_harness (CRN + paired CI): identical hybrid base except the mamba
   axis implementation, injected via the axis registry (subclass/inject,
   zero engine edits). Decisive arms only: mamba2 vs mamba3, ~3000+
   steps, bf16, real corpus, same pinned batch.
3. Decision rule (pre-registered): mamba3 wins iff paired-CI improvement
   is significant AND steps/s regression < 10%. A win means a deliberate
   base-spec commit + `runs/base/main` reset (snapshot is disposable per
   standing decision). A loss/tie means Mamba-2 stays and the finding is
   recorded.

## Sequencing vs the long run

The long run is currently stopped at step 197 with a resumable
checkpoint. Phase A is ~half a day and its winner applies cleanly to a
resumed run (pure speed, no math change). Phase B changes the MODEL —
if the user wants it tested, it must land BEFORE the long run
(otherwise the 20B-token investment locks in Mamba-2). Recommended
order: Phase B build+preflight and Phase A measurement in parallel →
Phase B A/B (~1 day incl. 2x3000 steps) → single spec commit(s) →
launch the long run fresh.

## Explicitly rejected — do not revisit without new evidence

- FlashAttention-4 on this GPU/mask (items 1–2): superseded by
  FlexAttention; re-evaluate only if the mask design itself changes.
- ModelOpt as a growth engine (item 3): growth stays our own research.
- FP8/NVFP4/2:4 at 38M scale (items 4, 6, 7): all three are
  large-GEMM technologies; the profiler shows our step is not
  GEMM-bound. Each carries a standing "revisit at scale X" note, not a
  door permanently closed — the growth vision will eventually reach the
  scale where they pay.
