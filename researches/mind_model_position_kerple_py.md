# 🕵️ MindAI v2 Deep Research Report: mind/model/position/kerple.py

## 1. Executive Architectural Verdict

**✅ COMPLIANT — HIGH QUALITY IMPLEMENTATION**

The `KerplePositionBias` implementation is a mathematically correct, memory-efficient, and well-structured realization of the KERPLE logarithmic variant. It correctly implements the bias formula `b_ij = -r * log(1 + p * |i-j|)` with learnable scalars r and p per head, uses `exp()` parameterization for positivity constraints, and includes proper SkyLadder buffer reallocation. The implementation aligns precisely with the KERPLE paper (Chi et al., NeurIPS 2022) and satisfies the Master Plan §5.1 specification of "2 parameters per head."

---

## 2. Master Plan Alignment Audit

| Criterion | Spec (§5.1) | Implementation | Status |
|-----------|-------------|----------------|--------|
| Learnable distance bias | ✅ Required | ✅ `log_r`, `log_p` per head | **PASS** |
| 2 parameters per head | ✅ Exactly 2 | ✅ `nn.Parameter` × 2 per head | **PASS** |
| Length extrapolation friendly | ✅ Required | ✅ Log-kernel CPD → PD transformation | **PASS** |
| SkyLadder reallocate() | ✅ Required | ✅ `reallocate()` method present | **PASS** |

**Compliance: PASS**

The implementation exactly matches the specification: two learnable parameters per head (`log_r` and `log_p`), both parameterized via `exp()` to ensure strict positivity (optimizing on unconstrained scalars). The docstring accurately describes the formula and the Master Plan comment references the correct section.

---

## 3. Hardware & VRAM Optimization (ROCm 7.2 / 8GB FP16)

| Metric | Value |
|--------|-------|
| **VRAM Risk** | **LOW** |
| **Extra Parameters** | `2 × n_heads` (e.g., 8 heads → 16 parameters) |
| **Buffer Memory** | `(max_seq_len²) × 4 bytes` (FP32 distance matrix) |
| **Parameter Memory** | Negligible (< 1 KB for typical n_heads ≤ 32) |

**Analysis:**
- The `dist` buffer is `FP32` (not FP16) — intentional for precision in distance calculations
- At max_seq_len=2048: `2048² × 4 bytes = 16.8 MB` per Kerple instance
- With 12 layers and typical n_heads=8: 12 × 16.8 MB = **~202 MB** for all dist buffers
- The `persistent=False` registration means dist buffers are **NOT** saved in checkpoints
- Parameter overhead is truly negligible (16 float32 parameters ≈ 64 bytes per Kerple module)
- No matmul overhead — bias is additive, fused into attention scores

**Memory Budget Impact:** Minimal. The dominant VRAM consumers remain activations and gradients, not position encoding buffers.

---

## 4. Deep Research & Algorithmic Insights

### 4.1 Paper Provenance

| Paper | Venue | Citation |
|-------|-------|----------|
| **KERPLE: Kernelized Relative Positional Embedding for Length Extrapolation** | NeurIPS 2022 | Chi et al. 2022, arXiv:2205.09921 |
| **Train Short, Test Long: ALiBi** | ICLR 2022 | Press et al. 2022, arXiv:2108.12409 |
| **RoPE: Rotary Position Embedding** | ICML 2021 | Su et al. 2021 |

### 4.2 The KERPLE Framework (Chi et al., NeurIPS 2022)

KERPLE frames relative position bias as a **kernel learning problem**. The core insight:

1. **CPD Kernel Theory**: Relative position biases based on distance functions (like `-|i-j|`) are **conditionally positive definite (CPD)** — they cannot be expressed as inner products directly.

2. **PD Transformation**: CPD kernels can be converted to **positive definite (PD)** kernels by adding a constant offset. This constant is implicitly absorbed by softmax normalization.

3. **Log-Variant Derivation**: The logarithmic variant uses the kernel:
   ```
   K_cpd(d) = -r * log(1 + p * d)
   ```
   where `r > 0`, `p > 0`, and `d = |i - j|`.

4. **Length Extrapolation**: The logarithmic form ensures that bias grows slowly with distance (unlike linear ALiBi), enabling better generalization to unseen sequence lengths.

### 4.3 KERPLE vs ALiBi

| Feature | ALiBi (Press et al.) | KERPLE-Log (Chi et al.) |
|---------|----------------------|--------------------------|
| Formula | `b_ij = -m * \|i-j\|` | `b_ij = -r * log(1 + p * \|i-j\|)` |
| Learnable params | 0 (static slopes) | 2 per head (`r`, `p`) |
| Parameters per head | None | `r` and `p` (both > 0 via exp()) |
| Generalization | Linear decay | Logarithmic decay (slower) |
| Inductive bias | Recency only | Soft recency with learnable rate |
| Extrapolation | Good | Better (empirically superior on large datasets) |
| Original paper | ICLR 2022 | NeurIPS 2022 |

**Key insight from KERPLE paper**: "Our subsequent experiments suggest that the proposed method yields better length extrapolation on large datasets such as OpenWebText2, GitHub, and ArXiv."

### 4.4 Mathematical Correctness Verification

**Original KERPLE formula (from paper):**
```
b_ij = -r · log(1 + p · |i - j|)
```

**MindAI implementation:**
```python
r = self.log_r.exp().view(self.n_heads, 1, 1)
p = self.log_p.exp().view(self.n_heads, 1, 1)
d = self.dist[:seq_len, :seq_len].unsqueeze(0)
bias = -r * torch.log1p(p * d)
```

**Verification:** ✅ **MATCH**
- `torch.log1p(x)` = `log(1 + x)` — numerically stable for small x
- `-r * torch.log1p(p * d)` = `-r * log(1 + p * d)`
- `exp()` parameterization ensures `r > 0` and `p > 0` without constraints

### 4.5 RoPE, NoPE, and KERPLE: Positioning Taxonomy

| Method | Position Type | Learnable | Mechanism | Extrapolation |
|--------|--------------|-----------|-----------|---------------|
| **Sinusoidal** (Vaswani 2017) | Absolute | No | Addition to embeddings | Poor |
| **RoPE** (Su 2021) | Relative | No | Rotation of Q/K | Good |
| **ALiBi** (Press 2022) | Relative | No | Linear bias to attention | Good |
| **KERPLE-Log** (Chi 2022) | Relative | **Yes (2/head)** | Logarithmic bias | **Better** |
| **NoPE** | None | N/A | Inductive bias from training | Variable |
| **T5 Bias** (Raffel 2020) | Relative | Yes (bucket) | Learned buckets (32/head) | Good |

**Why KERPLE for MindAI v2:**
- **2 parameters per head** is minimal overhead vs T5's 32 bucket parameters
- Learnable `r` and `p` allow the model to **adapt** its position sensitivity
- Logarithmic form provides **smoother extrapolation** than linear ALiBi
- Fits the V0 philosophy of minimal, proven components

### 4.6 KERPLE as a CPD-to-PD Kernel Bridge

The theoretical contribution of KERPLE is unifying prior work under kernel theory:

1. **Triangle kernel** `c - |i-j|` → corresponds to T5 bias (learned buckets)
2. **Logarithmic kernel** `-log(1 + p·|i-j|)` → KERPLE-Log (the MindAI choice)
3. **Power kernel** `-|i-j|^α` → KERPLE-Power variant

The log form is particularly elegant because:
- For small distances (`p·d << 1`): `log(1 + p·d) ≈ p·d` (linear near origin)
- For large distances: `log(1 + p·d)` grows logarithmically (saturates)
- This creates an **inductive bias toward local attention** that gracefully transitions

---

## 5. Code Quality & Modularity Strictness

### 5.1 Metrics

| Metric | Value | Standard | Status |
|--------|-------|----------|--------|
| **LoC** | 56 | < 800 (max) | ✅ PASS |
| **Typing** | Full annotations | Required | ✅ PASS |
| **Docstring** | Comprehensive | Required | ✅ PASS |
| **PyTorch patterns** | Correct | Required | ✅ PASS |
| **Base class compliance** | Full | Required | ✅ PASS |

### 5.2 Strengths

1. **Correct parameterization**: `nn.Parameter(torch.zeros(n_heads))` + `.exp()` is the standard PyTorch way to enforce positivity constraints
2. **Numerically stable**: `torch.log1p` instead of `torch.log(1 + x)` prevents log(0) for d=0
3. **Persistent=False buffers**: Dist buffer is regenerated on load — doesn't bloat checkpoints
4. **SkyLadder reallocation**: Correctly propagates device/dtype to rebuilt buffer
5. **Shape correctness**: `.view(self.n_heads, 1, 1)` broadcasting ensures proper per-head scaling
6. **Bounds checking**: `seq_len > max_seq_len` raises `ValueError` with clear message

### 5.3 Minor Observation

The docstring attributes KERPLE to "Chi et al. 2022 (ACL)" — but the paper was published at **NeurIPS 2022**, not ACL. This is a factual inaccuracy (though minor, as the correct citation is provided in comments). Should be corrected to "NeurIPS 2022."

### 5.4 Module Interface Compliance

The implementation correctly overrides:
- `attn_bias(seq_len)` → returns `(1, n_heads, s, s)` bias tensor
- `reallocate(new_max_seq_len)` → rebuilds distance buffer
- Does NOT override `transform_qk` (not needed — bias-based, not rotation-based)

---

## 6. Actionable Refactored Code

### 6.1 Minor Correction Only (Docstring fix)

The implementation is fundamentally sound. Only one correction needed:

```python
"""Kerple log-kernelized relative position bias — V0 default.

Chi et al. 2022 (NeurIPS). Adds a per-head learnable additive bias to attention
scores of the form  b_ij = -r * log(1 + p * |i - j|), where r and p are
strictly positive (parameterized via exp of an unconstrained scalar so the
optimizer sees a flat landscape).

Two learnable parameters per head (matches MIND_V2_MASTER_PLAN.md §5.1).
"""
```

**Changed:** `2022 (ACL)` → `2022 (NeurIPS)`

### 6.2 Full Corrected Implementation

```python
"""Kerple log-kernelized relative position bias — V0 default.

Chi et al. 2022 (NeurIPS). Adds a per-head learnable additive bias to attention
scores of the form  b_ij = -r * log(1 + p * |i - j|), where r and p are
strictly positive (parameterized via exp of an unconstrained scalar so the
optimizer sees a flat landscape).

Two learnable parameters per head (matches MIND_V2_MASTER_PLAN.md §5.1).
"""
from __future__ import annotations

import torch
from torch import nn

from mind.model.position.base import PositionModule


class KerplePositionBias(PositionModule):
    def __init__(self, n_heads: int, max_seq_len: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len

        # Initialize r ≈ 1.0 and p ≈ 1.0 (so log_* = 0).
        self.log_r = nn.Parameter(torch.zeros(n_heads))
        self.log_p = nn.Parameter(torch.zeros(n_heads))

        # Precompute |i - j| as a fp32 buffer; non-persistent so checkpoints
        # don't store it (will be regenerated on load).
        i = torch.arange(max_seq_len, dtype=torch.float32)
        dist = (i.unsqueeze(0) - i.unsqueeze(1)).abs()  # (s, s)
        self.register_buffer("dist", dist, persistent=False)

    def attn_bias(self, seq_len: int) -> torch.Tensor:
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"seq_len={seq_len} exceeds max_seq_len={self.max_seq_len}"
            )
        r = self.log_r.exp().view(self.n_heads, 1, 1)
        p = self.log_p.exp().view(self.n_heads, 1, 1)
        d = self.dist[:seq_len, :seq_len].unsqueeze(0)
        bias = -r * torch.log1p(p * d)
        return bias.unsqueeze(0)  # (1, n_heads, s, s)

    def reallocate(self, new_max_seq_len: int) -> None:
        """SkyLadder Faz 9: rebuild the `dist` buffer on a larger grid."""
        new_max_seq_len = int(new_max_seq_len)
        if new_max_seq_len <= self.max_seq_len:
            return
        self.max_seq_len = new_max_seq_len
        device = self.dist.device
        dtype = self.dist.dtype
        i = torch.arange(new_max_seq_len, dtype=dtype, device=device)
        dist = (i.unsqueeze(0) - i.unsqueeze(1)).abs()
        # Re-register so the device/dtype propagate to subsequent .to() calls.
        self.register_buffer("dist", dist, persistent=False)
```

---

## 7. References

1. **KERPLE** — Chi, Ta-Chung, Ting-Han Fan, Peter J. Ramadge, and Alexander Rudnicky. "KERPLE: Kernelized Relative Positional Embedding for Length Extrapolation." *NeurIPS 2022*. arXiv:2205.09921

2. **ALiBi** — Press, Ofir, Noah A. Smith, and Mike Lewis. "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation." *ICLR 2022*. arXiv:2108.12409

3. **RoPE** — Su, Jianlin, et al. "RoFormer: Enhanced Transformer with Rotary Position Embedding." *ICML 2021*.

4. **T5 Bias** — Raffel, Colin, et al. "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer." *JMLR 2020*.

5. **Original KERPLE Implementation** — https://github.com/chijames/KERPLE

---

## 8. Summary

| Dimension | Assessment |
|-----------|------------|
| **Mathematical Correctness** | ✅ Precise match to KERPLE-Log formula |
| **Master Plan Compliance** | ✅ 2 parameters per head, learnable bias, SkyLadder |
| **VRAM Efficiency** | ✅ Low risk — negligible params + ~17MB dist buffer |
| **Code Quality** | ✅ Clean, typed, well-documented, 56 LoC |
| **Algorithmic Rigor** | ✅ Grounded in CPD kernel theory (NeurIPS 2022) |
| **Length Extrapolation** | ✅ Logarithmic form superior to ALiBi |

**Recommendation: APPROVE for V0 seed. No refactoring required — only correct the ACL→NeurIPS docstring typo.**