# Findings — NVFP4 frozen-base (2026-07-16)

## 0. The pool question (answered before any code)
Putting NVFP4 twins in the **selector pool** is the wrong move: the pool is
architecture-only, precision lives at the training-loop level (`PrecisionContext`)
and is orthogonal; and the selector scores on **CE/quality**, never speed — so a
lossy-but-faster twin can only look equal-or-worse and would be rejected. The
right home for NVFP4 is the **frozen base** (forward-only, `no_grad`, backward
already stops there). That reframing IS this experiment.

## 1. Phase A pre-flight result (GPU, real trained base, dim448/16L)
`results/preflight_base_degradation.json`. bf16 base CRN CE = **3.793**.

| arm | what | CRN CE | ΔCE vs bf16 | final drift | logit KL | FP4 weights |
|-----|------|--------|-------------|-------------|----------|-------------|
| w4a16 | weight-only, all layers | 4.453 | +0.660 | 0.449 | 0.749 | 87/87 |
| w4a4  | W4A4, all layers | 5.505 | +1.712 | 0.651 | 1.814 | 87/87 |
| w4a4_hadamard | W4A4 + block-Hadamard-16 | 5.561 | +1.768 | 0.641 | 1.946 | 87/87 |
| **balanced_wonly** | **weight-only on robust; softmax bf16** | **4.083** | **+0.291** | 0.315 | 0.338 | 65/87 |
| balanced_a4 | W4A4 on robust; softmax bf16 | 4.660 | +0.867 | 0.468 | 0.961 | 65/87 |

**Winner = `balanced_wonly`**: least harm (+0.29 CE), zero activation risk, still
65/87 base linears in FP4 → real frozen-base VRAM saving. Protecting the softmax
weights too is what halves plain all-weight-only (+0.66 → +0.29).

## 2. Mechanism — where the damage is
Per-block hidden drift (w4a4) is small and controlled through blocks 0–7
(all <0.18), then **detonates at block 8** (drift 1.137 > 1.0 = error exceeds
signal): `[.05,.08,.08,.09,.11,.13,.17,.18, 1.14, ...]`. Block 8 is
**SoftmaxAttention** — the textbook NVFP4 failure mode: softmax attention emits
massive-activation / attention-sink outliers that 4-bit *activation* quant (A4)
cannot hold. The mamba2 / sparse blocks tolerate weight-quant fine.

Two levers tested here:
- **A4 is the villain, not weights.** w4a16 is +0.66; adding A4 (w4a4) jumps to
  +1.71. So the least-harm path drops A4 entirely.
- **Block-Hadamard-16 did NOT rescue A4** (+1.71 → +1.77, marginally worse). The
  16-element block rotation is too *local*: softmax outliers concentrate in
  specific CHANNELS, so per-block spreading just raises the block scale. The real
  fix is a FULL-dim (QuaRot / SpinQuant) rotation — a separate, larger job. Left
  as an open lever, not attempted here.
- With A4 off, restricting weight-quant to the FP4-robust (non-softmax) blocks
  (`balanced_wonly`) tames block 8 drift from 1.14 → 0.53 and lands ΔCE +0.29.

## 3. Applied balanced policy (least-harm, real-benefit)
`nvfp4_emulation.balanced_frozen_base_specs(net, island_start_idx)` codifies the
winner: **weight-only NVFP4 on the FP4-robust base blocks, softmax blocks left
BF16, no activation quant, no rotation.** ΔCE +0.29 on the base forward, zero
activation risk, 65/87 base linears in FP4. Modular, injectable via `apply_nvfp4`;
NOT promoted into `evolutionai/` (promotion is a deliberate separate commit — the
experiment folder is the audit record, per the standing rule).

Per the core principle (degradation = METHOD flaw, not "FP4 fails"): naive W4A4 at
dim448 was too lossy, and we FIXED the method (drop A4, protect softmax, restrict
to robust layers) down to a +0.29 base cost rather than concluding a NO-GO.

## 4. Open levers (bigger jobs, not attempted)
- **Full-dim QuaRot / SpinQuant rotation** to make A4 viable → unlocks real
  tensor-core *speed* (block-Hadamard-16 was too local; see §2).
- **GPTQ / AWQ weight calibration** to push the weight-only floor below +0.29.
- **Scale**: robustness grows with width AND the frozen-base saving grows with
  depth (CLAUDE.md §2.5) — the real payoff is a larger base.

## 5. Next concrete step (the real "is it worth it")
Phase A **full**: drive the real `probe()` grow+train on a `balanced_wonly`
frozen base vs BF16, paired over N candidates (CRN + ab_harness). Question: does
the growing island absorb the +0.29 base shock (given freed VRAM → bigger island)
and still improve? The pre-flight measures the base ALONE; only the grow run
answers the trade. Phase B (real steps/sec + VRAM) needs torchao.

## 6. What is durable / reusable
- `code/nvfp4_emulation.py` — faithful NVFP4 fake-quant (E2M1 + 16-block E4M3 +
  FP32, GPU-tested: exact grid round-trip), block-Hadamard-16 rotation (exact
  cancel, 1.8e-7), spec-based `apply_nvfp4` injector (per-linear act/rotate, no
  double-quant), `balanced_frozen_base_specs` policy. No `evolutionai/` edit.
- `code/preflight_base_degradation.py` — the base-degradation harness (5 arms).
