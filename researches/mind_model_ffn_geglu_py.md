# 🕵️ MindAI v2 Deep Research Report: mind/model/ffn/geglu.py

## 1. Executive Architectural Verdict

**APPROVED — PRODUCTION READY** ✅

The `geglu.py` implementation is a mathematically correct, parameter-efficient GeGLU FFN that closely follows the seminal paper. The code is clean, minimal (21 lines), and well-documented. It correctly implements the GELU-gated linear unit formula and is ready for use in the evolutionary pool. The main consideration is that the **hidden_dim should be set to ~2/3 of the standard 4× expansion** (e.g., 256 instead of 384 for dim=128) to maintain parameter-count parity with vanilla FFN — a calibration choice left to the mutation system.

---

## 2. Master Plan Alignment Audit

| Check | Status | Evidence |
|-------|--------|---------|
| §5.3 FFN Axis — "GeGLU varyantı" | ✅ PASS | Class is `GeGLU`, uses `F.gelu` on gate |
| Modularity: one file, one responsibility | ✅ PASS | 21 lines, single class |
| No bias terms (per Shazeer 2020) | ✅ PASS | All three Linear layers have `bias=False` |
| Three-matrix design (gate, up, down) | ✅ PASS | `gate_proj`, `up_proj`, `down_proj` |
| Consistent with `swiglu.py` pattern | ✅ PASS | Identical structure, only activation differs |

**Alignment Analysis:** The implementation fully complies with §5.3 which specifies GeGLU as a GLU variant using GELU. It also maintains structural consistency with the sibling `swiglu.py` (V0 default), differing only in the activation function — exactly as intended by the evolutionary architecture.

---

## 3. Hardware & VRAM Optimization (ROCm 7.2 / 8GB FP16)

| Metric | Value | Risk Assessment |
|--------|-------|-----------------|
| **Parameters per layer** | `3 × dim × hidden_dim` | Low |
| **V0 layer (dim=128, hidden=384)** | 147,456 params ≈ 0.29 MB FP16 | 🟢 LOW |
| **4-layer FFN contribution** | ~1.18 MB FP16 | 🟢 NEGLIGIBLE |
| **Activation memory** | `2 × batch × seq × hidden_dim` tensors | 🟢 LOW |

**VRAM Risk: LOW** — GeGLU has identical parameter count to SwiGLU. With the V0 configuration, the entire FFN stack uses ~1.2 MB FP16 — a rounding error on 8GB VRAM. No memory concerns.

**Parameter Count Formula:**
```
Vanilla FFN (2 matrices):     2 × dim × (4×dim)  = 8 × dim²
GeGLU/SwiGLU (3 matrices):    3 × dim × hidden_dim
To match vanilla:              hidden_dim = (8/3) × dim ≈ 2.67 × dim
```

---

## 4. Deep Research & Algorithmic Insights

### 4.1 Original Paper Citation

> **"GLU Variants Improve Transformer"** — Noam Shazeer, Google (2020)  
> arXiv: [2002.05202](https://arxiv.org/abs/2002.05202)  
> TLDR: Gated Linear Units with GELU (GeGLU) and Swish (SwiGLU) activations outperform ReLU and vanilla GELU in Transformer FFN layers.

### 4.2 Mathematical Definition

The GeGLU FFN is defined as:

```
FFN_GeGLU(x, W, V, W₂) = (GELU(xW) ⊗ xV)W₂
```

Where:
- `W` → `gate_proj` (dim → hidden_dim)
- `V` → `up_proj` (dim → hidden_dim)
- `W₂` → `down_proj` (hidden_dim → dim)
- `GELU(x) = x × Φ(x)` — the Gaussian CDF weight function
- `⊗` → element-wise multiplication

### 4.3 GELU Activation Properties

GELU (Gaussian Error Linear Unit) was introduced by Hendrycks & Gimpel (2016) and independently discovered as an optimal approximator. Unlike ReLU which is a hard threshold, GELU is a smooth, probabilistic gating:

```
GELU(x) = x × Φ(x)         where Φ is the CDF of the standard normal distribution
```

**Key properties:**
- Smooth transition through zero (differentiable everywhere)
- Slight negative output for x ≈ -0.5 (min ≈ -0.17)
- Asymptotically approaches identity for large positive x
- Probabilistic interpretation: weights inputs by likelihood under Gaussian distribution
- **No dead neurons** (unlike ReLU which zeros negative inputs entirely)

### 4.4 GeGLU vs SwiGLU: Detailed Comparison

| Property | GeGLU | SwiGLU |
|----------|-------|--------|
| **Gate activation** | GELU(x) = x·Φ(x) | Swish(x) = x·σ(x) |
| **Paper** | Shazeer 2020 | Shazeer 2020 |
| **T5 perplexity (524K steps)** | **1.633** (best) | 1.636 |
| **GLUE score** | 84.12 | 84.36 |
| **SuperGLUE score** | 73.96 | 74.56 |
| **Implementation** | `F.gelu(gate) * up` | `F.silu(gate) * up` |
| **Dead zone problem** | None (smooth) | None (smooth) |

**When GeGLU outperforms SwiGLU:**
1. **Smaller models** — Recent research ([aardxiv:2510.00013](https://aardxiv.org/pdf/2510.00013/)) shows GeGLU achieves **0.6% lower validation perplexity** than SwiGLU on models with 40M-83M parameters
2. **Shallow networks** — GELU's gentler negative dip may aid gradient flow in fewer layers
3. **Encoder-style models** — GeGLU was originally designed for encoder-decoder (T5); may suit BERT-style models better
4. **Numerical stability** — GELU has more symmetric asymptotic behavior; Swish's exponential in sigmoid can cause larger activation spikes

**When SwiGLU outperforms GeGLU:**
1. **Very large autoregressive models** — PaLM (540B), LLaMA, Mistral all use SwiGLU
2. **Deeper architectures** — Swish's deeper negative dip (min ≈ -0.28 vs GELU's -0.17) may provide stronger regularization
3. **Some downstream benchmarks** — SwiGLU scored slightly higher on SuperGLUE in Shazeer's experiments

### 4.5 State-of-the-Art Usage

Major models using GLU variants:

| Model | Size | FFN Type | Citation |
|-------|------|----------|----------|
| **T5** | Base/Large | GeGLU & SwiGLU (ablation) | Shazeer 2020 |
| **PaLM** | 540B | SwiGLU | Chowdhery et al. 2022 |
| **LLaMA 1/2/3** | 7B-70B | SwiGLU | Touvron et al. 2023 |
| **Mistral** | 7B | SwiGLU | Jiang et al. 2023 |
| **Gemma** | 2B-7B | GeGLU | Google AI, 2024 |
| **DeepSeek-V2** | 236B | DeepSeek-MoE with SwiGLU | DeepSeek AI, 2024 |

### 4.6 Parameter Efficiency Analysis

**Critical insight from Shazeer 2020:** GeGLU/SwiGLU have **3 weight matrices** vs 2 for vanilla FFN. To maintain parameter parity:

```
Standard FFN:  2 × dim × (4×dim) = 8×dim² params
GeGLU:        3 × dim × hidden_dim

For equal params: hidden_dim = (8/3) × dim ≈ 2.67 × dim
```

For V0 (dim=128):
- Standard FFN hidden: 512 params
- GeGLU equivalent: `int(2/3 × 4 × 128) = int(341.33) = 341` → use 384 for simplicity
- Actual V0 hidden_dim=384 gives: `3 × 128 × 384 = 147,456` params
- vs vanilla FFN: `2 × 128 × 512 = 131,072` params
- **+12.5% parameter overhead** for same hidden_dim (not 50% as commonly misunderstood — the reduction factor is already baked in)

---

## 5. Code Quality & Modularity Strictness

### 5.1 Metrics

| Metric | Value | Assessment |
|--------|-------|------------|
| **Lines of Code** | 21 | ✅ EXCELLENT (max 800) |
| **Cyclomatic Complexity** | 1 | ✅ MINIMAL |
| **Type Annotations** | ✅ Complete | `dim: int, hidden_dim: int → torch.Tensor` |
| **Docstring** | ✅ Present | References Shazeer 2020, explains structure |
| **Bias terms** | ✅ Correctly omitted | `bias=False` on all layers |
| **Imports** | ✅ Minimal | Only torch essentials |

### 5.2 PyTorch Best Practices Checklist

| Practice | Status | Notes |
|----------|--------|-------|
| `bias=False` (per paper) | ✅ | No bias terms per Shazeer 2020 recommendation |
| `super().__init__()` | ✅ | Proper inheritance |
| No in-place ops | ✅ | `F.gelu` is safe, not `F.gelu_` |
| Shape consistency | ✅ | `gate_proj(x)` shape: `(..., dim) → (..., hidden_dim)` |
| Element-wise mult | ✅ | `*` operator is correct for element-wise |
| Return dimension | ✅ | `down_proj` returns `(..., dim)` matching input |

### 5.3 Comparison with SwiGLU (V0 Default)

The implementations are **structurally identical**:

```python
# SwiGLU (swiglu.py)
return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

# GeGLU (geglu.py)
return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))
```

This consistency is **ideal for evolutionary algorithms** — the only difference is the activation function, enabling fair ablation studies of activation functions within the mutation pool.

---

## 6. Actionable Refactored Code

**No refactoring required** — the implementation is correct and complete.

The current 21-line implementation is production-ready:

```python
"""GeGLU FFN — gated GELU variant (Shazeer 2020).

Identical structure to SwiGLU, but uses GELU instead of SiLU on the gate.
Same parameter count: 3 * dim * hidden.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GeGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))
```

### 6.1 Optional Enhancement (Future Consideration)

If the evolutionary system benefits from bias terms (for deeper optimization), a variant could be added:

```python
# Optional bias-enabled variant — not recommended per Shazeer 2020
class GeGLU_Bias(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=bias)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))
```

However, **the current bias-free implementation is recommended** as it matches the paper exactly.

---

## 7. Evolutionary Positioning Notes

| Axis | GeGLU Role | Advantage over SwiGLU |
|------|------------|---------------------|
| **FFN Activation** | Alternative gate activation | May excel in smaller/shallower models |
| **Mutation Candidate** | A1 (atom_swap) target | Direct swap with SwiGLU, ReLU², vanilla |
| **Fitness Signal** | Perplexity on val bucket | Monitor TR-general, EN-general |

**Recommended mutation pairing:** GeGLU ↔ SwiGLU as a first-order atom_swap pair, since they share identical structure and differ only in activation function.

---

## References

1. **Shazeer, N.** (2020). *GLU Variants Improve Transformer*. arXiv:2002.05202. https://arxiv.org/abs/2002.05202
2. **Hendrycks, D., & Gimpel, K.** (2016). *Gaussian Error Linear Units (GELUs)*. arXiv:1606.08415.
3. **Ramachandran, P., Zoph, B., & Le, Q.V.** (2017). *Swish: A Self-Gated Activation Function*. arXiv:1710.05941.
4. **Dauphin, Y.N., et al.** (2016). *Language Modeling with Gated Convolutional Networks*. arXiv:1612.08083.
5. **Touvron, H., et al.** (2023). *LLaMA: Open and Efficient Foundation Language Models*. Meta AI.
6. **Jiang, A.Q., et al.** (2023). *Mistral 7B*. arXiv:2310.06825.
7. **Chowdhery, A., et al.** (2022). *PaLM: Scaling Language Modeling with Pathways*. Google.
8. **aardxiv:2510.00013** (2025). *Gated Gaussian Error Linear Units (GEGLU) Provide Consistent Improvements Over Standard SwiGLU Implementations*.
