# NVFP4 frozen-base forward — experiment protocol (2026-07-16)

## Question
The Lego builder selects architecture blocks; a user asked whether NVFP4
(4-bit) versions of pieces belong in the selector pool. Decision (see the
conversation + `findings.md`): **NO** — precision is orthogonal to the
architecture pool, and the selector scores on CE/quality, not speed, so it
would never pick a lossy-but-faster twin. The RIGHT place for NVFP4 in this
codebase is the **frozen base** (already forward-only, under `no_grad`,
backward stops at it). So the real experiment is:

> Can we run the FROZEN BASE forward in NVFP4 (W4A4) and still let the growing
> island improve — trading a little base fidelity for freed VRAM → bigger
> island → same-or-better grown CE?

## Target scheme (pinned before writing code)
**W4A4 NVFP4**, the "fast" Blackwell form (both operands 4-bit → tensor-core
speedup). W4A16 (weight-only: VRAM win, no compute speedup) is the
accuracy-safe fallback and is measured alongside.

NVFP4 numerics (faithfully emulated in `code/nvfp4_emulation.py`):
- element E2M1 (magnitudes {0,.5,1,1.5,2,3,4,6}, max 6)
- 16-element micro-blocks along the contracted dim
- per-block scale in E4M3 (FP8) — lossy, kept faithful
- one per-tensor FP32 scale (two-level)

## Why emulation
torchao / transformer_engine are NOT installed (checked both venvs). No real
FP4 kernel exists on this box yet. The RISKY question is accuracy, and
fake-quant answers it exactly (snap to the NVFP4 grid, dequant, run the real
harness) — WITHOUT the speed/VRAM win. Speed/VRAM is Phase B (needs torchao;
`pip install --pre torchao --index-url .../nightly/cu130`).

## Injection (no `evolutionai/` edit — SUBCLASS/INJECT rule)
- weights: quantized in place once (base is frozen → never changes)
- activations (A4): `forward_pre_hook` on each base `nn.Linear`
- surface: the frozen base blocks `[0 .. island_start-1]`; the trainable island
  (last block) and lm_head tail stay BF16 (the island must stay high-precision
  per the "grown correctly MUST improve" principle).

## Phases
- **Phase A pre-flight** (`code/preflight_base_degradation.py`, GPU): quantize
  the whole trained base, measure base-forward CRN CE / hidden drift / logit KL
  vs BF16. Arms: `w4a16`, `w4a4`, `w4a4_protect_attn` (skip softmax-attention
  activation quant). Cheap decisive gate before spending a grow run. **DONE.**
- **Phase A full** (planned): drive the real `probe()` grow+train harness with a
  quantized frozen base vs BF16, paired over N sampled candidates (CRN +
  ab_harness verdict), base-precision the only variable. Read grown-CE as a
  TRADE, not pass/fail.
- **Phase B** (planned, needs torchao): real FP4 kernel → measure steps/sec and
  freed VRAM. Interpret a small win as scale-dependent — the frozen-base saving
  GROWS with base depth/width (CLAUDE.md §2.5); dim448/16L is tiny.

## Base
`runs/base/main/checkpoints/` (dim448, 16L, seq256), loaded via the
probe-discrimination `base_loader`. Data `data/data.bin`. CRN seed 0,
batch = `spec.micro_batch` (fill-VRAM).
