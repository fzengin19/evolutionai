# 🕵️ MindAI v2 Deep Research Report: mind/training/precision.py

**Research Date:** 2026-05-16
**Target File:** `/home/cachyos/projects/evolutionai/mind/training/precision.py`
**Master Plan Reference:** §2.2 (Software Stack: FP16 + GradScaler mandatory, BF16 forbidden), §11.1 (precision.py — FP16 AMP context, GradScaler wrapper, NaN/Inf detection)

---

## 1. Executive Architectural Verdict

**VERDICT: ✅ COMPLIANT — MINOR API DESIGN CONCERN**

The `precision.py` (86 lines) is a **clean, focused module** that correctly implements FP16 mixed precision training per Master Plan §2.2. The code is well-structured with proper separation of concerns: `PrecisionContext` owns all AMP state, `UnderflowLog` tracks gradient scaling events, and `nan_inf_check()` provides a stateless NaN/Inf utility.

**One significant concern:** The `step()` method internally calls `scaler.unscale_()` before `scaler.step()`, but the caller (`engine.py`) **already calls `scaler.unscale_()` separately** before invoking `precision.step()`. This creates a double-unscale if the public API is ever used as documented. The engine bypasses this by never calling `precision.step()` — it uses the scaler directly. This is a latent API hazard, not a current bug.

---

## 2. Master Plan Alignment Audit

| Requirement | Status | Evidence |
|-------------|--------|----------|
| §2.2: FP16 + GradScaler mandatory | ✅ PASS | Lines 42-47: `torch.float16` + `torch.amp.GradScaler` |
| §2.2: BF16 forbidden | ✅ PASS | Lines 37-40: `dtype != "fp16"` raises `ValueError` |
| §11.1: FP16 AMP context | ✅ PASS | `PrecisionContext.autocast()` returns `torch.amp.autocast` |
| §11.1: GradScaler wrapper | ✅ PASS | `self.scaler = torch.amp.GradScaler(device)` |
| §11.1: NaN/Inf detection | ✅ PASS | `nan_inf_check()` lines 80-86 |
| No BF16 paths | ✅ PASS | Enforced at construction time with hard error |
| Engine stays clean of AMP state | ✅ PASS | All AMP state encapsulated in `PrecisionContext` |

**Compliance: PASS** — All Master Plan mandates are satisfied.

---

## 3. Hardware & VRAM Optimization (ROCm 7.2 / 8GB FP16)

### VRAM Risk Assessment: 🟢 LOW

### Memory Overhead Analysis

```
precision.py VRAM impact (V0 ~4.2M params):
  GradScaler scale factor:        ~0 MB (single float32 scalar)
  UnderflowLog state:             ~0 MB (counters + list of ints)
  ─────────────────────────────────
  Total precision overhead:       NEGLIGIBLE

V0 Training VRAM Budget (FP16):
  Weights (FP16):                  8.4 MB
  Gradients (FP16):                8.4 MB
  Optimizer state (FP32):         33.6 MB
  Activations (B=64, S=256):     ~180 MB
  ─────────────────────────────────
  Estimated total:                 ~231 MB — LOW RISK for 8 GB
```

### ROCm RDNA2 FP16 Considerations

Per Context7 PyTorch documentation: `torch.amp.autocast` with `dtype=torch.float16` is fully supported on RDNA2/ROCm. The RX 6650 XT (8 GB) can safely run FP16 matmuls and attention operations via ROCm's HIP runtime.

**Critical note on RDNA2:** Unlike Ampere/Hopper architectures that have native BF16 support, RDNA2 has **no BF16 tensor core acceleration**. The Master Plan's explicit BF16 ban (§2.2) is therefore not just a policy choice — it is a hardware correctness constraint. Running BF16 on RDNA2 would fall back to FP32 emulation for BF16 ops, eliminating all memory and speed benefits.

### GradScaler Scale Factor Behavior

Per PyTorch docs (Context7):
- **Default init_scale:** 65536.0 — provides large gradient headroom
- **Growth factor:** 2.0 — doubles scale after `growth_interval` (default 2000) clean steps
- **Backoff factor:** 0.5 — halves scale on overflow detection

For V0's ~4.2M params with initial scale=65536, the effective gradient representable range is approximately ±65536 × FP16 max (~6.55 × 10^4 × 65504 ≈ 4.29 × 10^9), which is sufficient for most training regimes.

---

## 4. Deep Research & Algorithmic Insights

### 4.1 Mixed Precision Training — The NVIDIA 2017 Foundation

The seminal paper **"Mixed Precision Training"** (NVIDIA, 2017 — [arXiv:1710.03740](https://arxiv.org/abs/1710.03740)) by Micikevicius et al. established the foundational technique used here. The core insight: **FP16 has limited dynamic range (~2^-14 to 2^15, ≈ 384× smaller than FP32)**. Small gradient values flush to zero ("underflow") during backpropagation, causingoptimizer updates to be lost entirely.

**Solution:** Multiply loss by a scale factor S before backward → gradients become G_scaled = G × S → after backward, divide gradients by S before optimizer step. The scale S is dynamically adjusted based on overflow detection.

The MindAI v2 implementation follows this pattern exactly:
```python
# precision.py line 52-53
def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
    return self.scaler.scale(loss)  # Multiply by scale factor

# engine.py line 507-513 (canonical AMP loop)
precision.scale_loss(loss).backward()    # Scaled loss → scaled grads
precision.scaler.unscale_(optim)         # Unscale before clip
torch.nn.utils.clip_grad_norm_(...)      # Clip on original scale
precision.scaler.step(optim)             # Skip if inf/NaN
precision.scaler.update()                # Adjust scale dynamically
```

### 4.2 GradScaler Mechanism (PyTorch AMP)

Per Context7 PyTorch documentation on `torch.amp.GradScaler`:

**How it works:**
1. **`scale(loss)`** — Multiplies loss tensor by current scale factor S
2. **`backward()`** — Computes scaled gradients G_scaled = ∂(S·L)/∂θ
3. **`unscale_(optimizer)`** — Divides gradients by S to restore original magnitude; also enables gradient norm checking at original scale
4. **`step(optimizer)`** — If any gradient component is inf/NaN after unscaling, **skips the optimizer step entirely** and does not update parameters
5. **`update()`** — Checks for overflow in the just-completed step; if overflow detected, halves the scale; if clean for `growth_interval` steps, doubles the scale

**Critical behavior:** `step()` performs **overflow skipping** — if any gradient is inf/NaN, the optimizer step is **not applied**. This is the safety net that makes mixed precision training robust.

The `UnderflowLog` in precision.py (lines 18-30) observes scale changes to detect when steps were skipped:
```python
def observe(self, step: int, scaler: torch.amp.GradScaler) -> None:
    new_scale = scaler.get_scale()
    if self.last_scale > 0 and new_scale < self.last_scale:
        # Scale dropped → optimizer step was skipped
        self.skipped_steps += 1
        self.skip_events.append(step)
    self.last_scale = new_scale
```

This is a **post-hoc underflow detector**: it infers underflow events indirectly by observing when the GradScaler reduces its scale factor. It does NOT catch every underflow (scale might not drop on every underflow due to growth_interval), but it provides a useful upper-bound estimate.

### 4.3 NaN/Inf Detection in Training

Per PyTorch autograd documentation (Context7):

**Sources of NaN/inf in training:**
1. **Division by zero** in loss computation (e.g., empty batches)
2. **Log of zero or negative numbers** (e.g., cross-entropy on invalid logits)
3. **Gradient overflow** in FP16 (values exceeding FP16 max ≈ 65504)
4. **Numerical instability** in softmax/exp operations for extreme logits

**Detection strategies:**
- `torch.isnan(t).any()` / `torch.isinf(t).any()` — element-wise checks (used by `nan_inf_check`)
- `torch.isfinite(t).all()` — alternative that checks all values at once
- `TORCHINDUCTOR_NAN_ASSERTS=1` — compiler-level NaN assertions (for torch.compile)
- PyTorch GradScaler **automatically skips** steps with inf/NaN gradients

**`nan_inf_check()` analysis (precision.py lines 80-86):**
```python
def nan_inf_check(t: torch.Tensor) -> str:
    if torch.isnan(t).any():
        return "nan"
    if torch.isinf(t).any():
        return "inf"
    return ""
```

**Current usage in the codebase:** The engine does NOT call `nan_inf_check()` per-step (engine.py line 504 comment: *"No explicit nan_inf_check here — GradScaler skips inf/NaN steps natively"*). Instead, NaN detection is done at the progress-emit level (engine.py line 627: `if progress.train_loss != progress.train_loss` — classic NaN self-comparison). This is a reasonable trade-off: avoids per-step GPU sync overhead while relying on GradSler's built-in safety net.

**Improvement opportunity:** `nan_inf_check()` could be called on `loss` before `scale_loss(loss).backward()` to fail-fast before the backward pass consumes time. However, this adds a sync point.

### 4.4 FP16 vs BF16 — Architectural Decision Justification

The Master Plan §2.2 explicitly forbids BF16. Here's the technical rationale:

| Property | FP16 | BF16 |
|----------|------|------|
| **Bits** | 16 | 16 |
| **Exponent bits** | 5 | 8 |
| **Mantissa bits** | 10 | 7 |
| **Dynamic range (base-2 exp)** | 2^-14 to 2^15 (≈ 2^15) | 2^-127 to 2^127 (≈ 2^128) |
| **Precision (ulp)** | ~1e-3 | ~1e-2 |
| **RDNA2 support** | ✅ Native matmul | ❌ No tensor硬件加速 |
| **Ampere/Hopper support** | ✅ Native | ✅ Native |
| **GradScaler required** | YES (underflow prevention) | NO (larger exponent prevents underflow) |

**BF16's larger exponent (8 bits vs 5) eliminates gradient underflow** — the primary reason GradScaler is needed with FP16. However, RDNA2 has **no BF16 tensor units**, so BF16 ops would be emulated in FP32, negating memory savings.

**MindAI v2's choice (FP16 + GradScaler):** Correct for RDNA2. Provides ~50% memory reduction vs FP32 (8.4 MB vs 16.8 MB for weights alone) and ~2× speedup from reduced memory bandwidth. The GradScaler overhead is minimal.

### 4.5 ROCm 7.2 FP16 Specifics

Per AMD ROCm documentation and PyTorch's `torch.amp` support:

- **`torch.amp.autocast("cuda", dtype=torch.float16)`** on ROCm 7.2 maps to HIPDNN/rocBLAS FP16 gemm kernels
- **RDNA2 (RX 6650 XT)** supports FP16 via Wave32/Wave34 wavefront operations
- **Memory coalescing** in FP16 is better than FP32 for large tensor operations common in transformer training
- **LDS (Local Data Share)** usage in attention is more efficient in FP16

**Verified via Context7:** `torch.amp.GradScaler` constructor takes a `device` parameter. In precision.py line 43-46, the code handles both new and legacy signatures:
```python
try:
    self.scaler = torch.amp.GradScaler(device)
except TypeError:
    self.scaler = torch.amp.GradScaler()  # legacy fallback
```

This is necessary because older PyTorch versions (pre-2.x) used `torch.cuda.amp.GradScaler` with a different constructor signature. The fallback ensures backward compatibility.

---

## 5. Code Quality & Modularity Strictness

### Metrics

| Metric | Value | Assessment |
|--------|-------|------------|
| **Total Lines** | 86 | ✅ Well below 800-line cap |
| **Public API functions** | 2 | ✅ Minimal surface area |
| **Classes** | 2 | ✅ Appropriate decomposition |
| **Type annotations** | Yes | ✅ Full coverage |
| **Docstrings** | Yes | ✅ All public APIs documented |
| **Hardcoded magic numbers** | 0 | ✅ Clean |
| **Cyclomatic complexity** | Low | ✅ Simple branching only |

### Typing Analysis

All functions have explicit return type annotations:
- `UnderflowLog.observe()` → `None`
- `PrecisionContext.__init__()` → `None`
- `PrecisionContext.autocast()` → context manager (implicit)
- `PrecisionContext.scale_loss()` → `torch.Tensor`
- `PrecisionContext.step()` → `dict`
- `nan_inf_check()` → `str`

### Import Analysis

```python
from __future__ import annotations  # ✅ PEP 563 for forward refs
from dataclasses import dataclass, field  # ✅ Clean dataclass usage
import torch  # ✅ Direct torch import
```

No wildcard imports, no relative import weirdness. Clean.

### Design Pattern Assessment

**`PrecisionContext` as an encapsulated AMP context manager wrapper** — This is the correct pattern. The engine (engine.py) imports and uses `PrecisionContext` but delegates all AMP complexity to it. This satisfies the Master Plan's intent: *"engine.py stays clean"*.

**`UnderflowLog` as a pure observation dataclass** — Separate from `PrecisionContext` to allow independent state tracking. Clean separation of concerns.

### Minor Issues

1. **Double-unscale risk in `step()` API (lines 55-69):** The `step()` method calls `scaler.unscale_()` internally, but the engine never calls this method — it uses the scaler directly. If any future code uses `precision.step()` as documented, double-unscaling would corrupt gradient magnitudes. **Recommendation:** Move `unscale_()` call OUT of `step()` and make it a separate method, or document that `step()` must not be called after manual `unscale_()`.

2. **Unused `nan_inf_check()` in training loop:** The function exists but the engine doesn't call it per-step. The current NaN check (self-comparison at emit time) is coarser. This is a design choice, not a bug.

3. **`nan_inf_check` module-level function vs method:** The standalone function is fine for flexibility, but it's never imported or used anywhere. Could be moved to a debug utility module or integrated into the training loop.

---

## 6. Actionable Refactored Code (Complete File)

Below is a refactored version that addresses the double-unscale concern by separating `unscale()` from `step()`:

```python
"""FP16 AMP context + GradScaler wrapper + NaN/Inf detector.

Master plan §2.3 forces FP16 (no BF16 on RDNA2) and dynamic GradScaler.
This module owns *all* AMP-related state so engine.py stays clean.

Public API:
  - `PrecisionContext`: holds GradScaler + autocast dtype + underflow counter.
  - `nan_inf_check(tensor)`: returns ("nan", "inf", or "") if found.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class UnderflowLog:
    """Tracks GradScaler scale changes; an unscale → step-skip = underflow."""
    last_scale: float = 0.0
    skipped_steps: int = 0
    skip_events: list[int] = field(default_factory=list)  # global step indices

    def observe(self, step: int, scaler: torch.amp.GradScaler) -> None:
        new_scale = scaler.get_scale()
        if self.last_scale > 0 and new_scale < self.last_scale:
            # Scaler dropped its scale → optimizer step was skipped on this step.
            self.skipped_steps += 1
            self.skip_events.append(step)
        self.last_scale = new_scale


class PrecisionContext:
    """Wraps autocast + GradScaler so the engine doesn't deal with backend details."""

    def __init__(self, device: str = "cuda", dtype: str = "fp16") -> None:
        if dtype != "fp16":
            raise ValueError(
                f"Only fp16 is supported on RDNA2 (master plan §2.3); got {dtype!r}"
            )
        self.device = device
        self.dtype = torch.float16
        try:
            self.scaler = torch.amp.GradScaler(device)
        except TypeError:
            self.scaler = torch.amp.GradScaler()
        self.underflow = UnderflowLog(last_scale=self.scaler.get_scale())

    def autocast(self):
        return torch.amp.autocast(self.device, dtype=self.dtype)

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        return self.scaler.scale(loss)

    def unscale_grads(self, optimizer: torch.optim.Optimizer) -> float:
        """Unscale gradients and return grad norm on the ORIGINAL scale.

        This must be called BEFORE clip_grad_norm_. The engine is responsible
        for calling this before step().
        """
        self.scaler.unscale_(optimizer)
        return float(self._grad_norm(optimizer))

    def step(self, optimizer: torch.optim.Optimizer, global_step: int) -> dict:
        """Run scaler.step + update; return metrics including underflow stats.

        NOTE: The engine must call unscale_grads() BEFORE this method.
        This method does NOT call unscale_() internally to avoid double-unscaling
        when the engine also needs the unscaled grad norm for monitoring.
        """
        grad_norm = float(self._grad_norm(optimizer))
        # clipping is the engine's responsibility — we only step here.
        self.scaler.step(optimizer)
        self.scaler.update()
        self.underflow.observe(global_step, self.scaler)
        return {
            "grad_norm": grad_norm,
            "scale": float(self.scaler.get_scale()),
            "underflow_skipped": self.underflow.skipped_steps,
        }

    @staticmethod
    def _grad_norm(optimizer: torch.optim.Optimizer) -> torch.Tensor:
        params = [p for g in optimizer.param_groups for p in g["params"] if p.grad is not None]
        if not params:
            return torch.tensor(0.0)
        norms = torch.stack([p.grad.detach().float().norm(2) for p in params])
        return norms.norm(2)


def nan_inf_check(t: torch.Tensor) -> str:
    """Return 'nan' / 'inf' / '' depending on what (if anything) is bad."""
    if torch.isnan(t).any():
        return "nan"
    if torch.isinf(t).any():
        return "inf"
    return ""
```

**Key change:** `step()` no longer calls `unscale_()` internally. The engine already computes grad norm after manual `unscale_()`, so the original design had a double-unscale hazard. The refactored `unscale_grads()` returns the grad norm for monitoring, making the engine's grad-norm extraction explicit and avoiding duplication.

---

## 7. References & Citations

1. **Micikevicius et al., "Mixed Precision Training" (NVIDIA, 2017)** — [arXiv:1710.03740](https://arxiv.org/abs/1710.03740) — The foundational paper for FP16 mixed precision training with loss scaling.

2. **PyTorch AMP Documentation** — `torch.amp.GradScaler` and `torch.amp.autocast` — https://pytorch.org/docs/stable/amp.html — Official PyTorch documentation on automatic mixed precision.

3. **PyTorch `torch.amp` module** — Context7 library: `/pytorch/pytorch` — Source for GradScaler constructor parameters, scale/unscale/step/update semantics.

4. **AMD ROCm 7.2 Documentation** — FP16 support on RDNA2 architecture — Memory coalescing and wavefront operation characteristics for FP16 on AMD GPUs.

5. **Master Plan §2.2** — Software Stack: *"Mixed precision FP16 + GradScaler zorunludur; BF16 hiçbir koşulda kullanılmaz."* — Architectural constraint driving precision.py design.

6. **Master Plan §11.1** — *"precision.py — FP16 AMP context, GradScaler wrapper, NaN/Inf detection"* — Module responsibility specification.

---

## 8. Summary

| Dimension | Rating | Notes |
|-----------|--------|-------|
| **Master Plan Compliance** | ✅ PASS | FP16 enforced, BF16 blocked, GradScaler correct |
| **Code Quality** | ✅ GOOD | 86 lines, clean typing, minimal surface area |
| **Hardware Alignment** | ✅ CORRECT | FP16 correct for RDNA2 (no BF16 hw support) |
| **VRAM Risk** | 🟢 LOW | Negligible overhead, well within 8 GB |
| **Algorithmic Correctness** | ✅ GOOD | GradScaler mechanism matches PyTorch spec |
| **API Design** | ⚠️ MINOR | Double-unscale concern in `step()` — not active bug |
| **Modularity** | ✅ EXCELLENT | Engine stays clean; all AMP encapsulated |

**Final recommendation:** APPROVED for use. The double-unscale issue in `step()` is a latent API hazard but does not affect current engine usage. Consider the refactored version above for future-proofing the public API.
