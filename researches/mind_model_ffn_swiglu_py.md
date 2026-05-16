# 🕵️ MindAI v2 Deep Research Report: mind/model/ffn/swiglu.py

## 1. Executive Architectural Verdict

**✅ COMPLIANT — SWIGLU IMPLEMENTATION IS CORRECT AND WELL-DESIGNED**

The `swiglu.py` file implements the canonical SwiGLU formula exactly as specified by Shazeer 2020 (arXiv:2002.05202) and used in production by LLaMA, PaLM, Mistral, and virtually every modern LLM. The implementation is mathematically correct, hardware-efficient, and aligns with the Master Plan's §5.3 requirement for "Llama default" SwiGLU FFN.

**Mathematical Correctness Verification:**
```
FFN_SwiGLU(x) = (Swish(xW_gate) ⊗ xW_up) W_down

In the MindAI implementation:
  gate_proj: dim → hidden_dim  (W_gate)
  up_proj:   dim → hidden_dim  (W_up)
  down_proj:  hidden_dim → dim  (W_down)

  forward: down_proj(F.silu(gate_proj(x)) * up_proj(x))
         = W_down @ (Swish(x @ W_gate) ⊙ (x @ W_up))
         = (Swish(xW_gate) ⊙ xW_up) W_down  ✓

This matches the Shazeer 2020 canonical form: FFN_SwiGLU(x) = (Swish_1(xW) ⊗ xV) W_2
```

---

## 2. Master Plan Alignment Audit

* **Compliance:** ✅ **PASS**

* **Analysis:**

| Master Plan Requirement | Implementation | Status |
|---|---|---|
| §5.3: "SwiGLU — Llama default" | 3 weight matrices (gate, up, down), no biases | ✅ Exact match |
| §5.3: SwiGLU formula | `out = down(silu(gate(x)) * up(x))` | ✅ Mathematically correct |
| Parameter count formula | `3 * dim * hidden` documented | ✅ Accurate |
| V0 FFN: dim=128, hidden=384 | `3 * 128 * 384 = 147,456 per layer` | ✅ Matches §4.2 |
| No biases in FFN | All three projections use `bias=False` | ✅ Correct |
| Pre-RMSNorm companion | Expected in block.py, not FFN file | ✅ Separated concerns |

**File Role:** This file is the SwiGLU implementation for the FFN axis. According to §11, the FFN folder contains exactly 4 variants: `swiglu.py`, `geglu.py`, `vanilla.py`, `relu2_ffn.py`. Each file is a drop-in replacement via the dispatcher pattern.

---

## 3. Hardware & VRAM Optimization (ROCm 7.2 / 8GB FP16)

* **VRAM Risk:** 🟡 **MEDIUM**

* **Analysis:**

| Parameter | Value | VRAM Impact |
|---|---|---|
| Per-layer param count | `3 * dim * hidden = 3 * 128 * 384 = 147,456` | ~295 KB (FP16) |
| V0 FFN total (4 layers) | `4 * 147,456 = 589,824` | ~1.18 MB (FP16) |
| Activation memory (seq=256, batch=B) | `2 * B * seq * hidden_dim * 2 (forward + backward)` | ~2B MB |
| Total model (approx) | ~0.85 MB FFN + 3.34 MB embedding | Well within 8GB |

**Key Observations:**

1. **Activation memory is the actual constraint**, not parameters. For `batch=32, seq=256, hidden=384`:
   - Per-layer activation: `32 * 256 * 384 * 2 (silu + up) * 2 (fw+bw)` ≈ 50 MB
   - 4 layers → ~200 MB activation memory
   - This is very manageable on 8GB VRAM

2. **SwiGLU vs Vanilla FFN at same param count:**
   - Vanilla FFN: `2 * dim * (4*dim) = 2 * 128 * 512 = 131,072 params`
   - SwiGLU with `2/3` reduction: `3 * dim * (8/3 * dim) = 3 * 128 * 341 ≈ 131,072 params`
   - LLaMA uses `hidden = int(2 * 4 * dim / 3)` ≈ `2.67 * dim` for parameter parity
   - MindAI V0 uses `hidden = 384 = 3 * dim` which gives **50% more params** than vanilla FFN at 4*dim expansion

3. **Recommendation:** If VRAM becomes tight, consider reducing `hidden_dim` to `int(2 * 3 * dim / 3) = 2 * dim = 256` to achieve parameter parity with vanilla FFN while retaining SwiGLU's quality benefits.

---

## 4. Deep Research & Algorithmic Insights

### 4.1 The Origin: Gated Linear Units (GLU)

**Paper:** "GLU Variants Improve Transformer" — Noam Shazeer, arXiv:2002.05202, February 2020

Gated Linear Units were introduced by Dauphin et al. 2016 (arXiv:1612.08083) as a mechanism where two linear projections of the input are combined via element-wise product, with one projection first passed through a sigmoid gate. This creates a multiplicative interaction that allows the network to selectively pass or suppress information per-dimension.

**GLU Definition (Dauphin et al.):**
```
GLU(x, W, V, b, c) = σ(xW + b) ⊗ (xV + c)
```

The gate values (sigmoid output) control how much of the value pathway passes through. This is fundamentally different from additive bottlenecks (ReLU) because:
- **Multiplicative** gating allows sharper, data-dependent filtering
- **Sigmoid** provides soft-gating (0 to 1 range) rather than hard zeros
- The gate can learn to activate/deactivate features conditionally

### 4.2 SwiGLU: Swish-Gated Linear Unit

**Paper:** "Searching for Activation Function" — Ramachandran et al., 2017 (Swish discovery); Shazeer 2020 (SwiGLU integration)

**Swish/SiLU Definition:**
```
Swish(x) = x · σ(x) = x / (1 + e^(-x))
```

Also known as SiLU (Sigmoid Linear Unit), first coined in Hendrycks & Gimpel 2016 and independently discovered as "SWISH" by Ramachandran et al. 2017.

**Why Swish over Sigmoid in SwiGLU?**

| Property | Sigmoid | Swish (SiLU) |
|---|---|---|
| Formula | σ(x) | x · σ(x) |
| Self-gating | No | Yes (input gates itself) |
| Gradient for x < 0 | Vanishes | Non-zero (x · σ(x) derivative has xσ'(x) term) |
| Monotonic | Yes | No (non-monotonic near 0) |
| Output range | (0, 1) | (-0.278, ∞) approximately |

**Swish's Self-Gating Property:** The key insight is that Swish is a *self-gating* activation — the input value `x` determines its own gate multiplier. For large positive `x`: `σ(x) ≈ 1`, so output ≈ `x` (pass-through). For large negative `x`: `σ(x) ≈ 0`, so output ≈ `0` (suppressed). Near zero, both terms contribute, creating a smooth transition.

**SwiGLU FFN Definition (Shazeer 2020):**
```
FFN_SwiGLU(x, W, V, W_2) = (Swish_1(xW) ⊗ xV) W_2
                          = ((xW · σ(xW)) ⊙ (xV)) W_2
```

**Experimental Results from Shazeer 2020 (T5-base, C4 dataset):**

| FFN Variant | Perplexity @ 65K steps | Perplexity @ 524K steps |
|---|---|---|
| FFN_ReLU (baseline) | 1.997 | 1.677 |
| FFN_GeGLU | 1.942 | 1.633 |
| **FFN_SwiGLU** | **1.944** | **1.636** |
| FFN_ReGLU | 1.953 | 1.645 |
| FFN_Bilinear | 1.960 | 1.648 |

**Conclusion:** GeGLU and SwiGLU produced the best perplexities, significantly outperforming the ReLU baseline. SwiGLU was chosen for MindAI V0 over GeGLU because:
1. SiLU is simpler (no Gaussian error function approximation needed)
2. Self-gating property provides smooth, input-dependent behavior
3. Widely adopted in production (LLaMA, Mistral, etc.)

### 4.3 Why SwiGLU Dominates Modern LLMs

**LLaMA (Meta, 2023-2024):** Uses SwiGLU with `hidden_dim = int(2 * 4 * dim / 3)` rounded to multiple of 256. No biases anywhere in FFN.

**Formula from Llama model.py:**
```python
hidden_dim = int(2 * hidden_dim / 3)  # 2/3 scaling
hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)  # Round up
# w1 = gate_proj, w3 = up_proj, w2 = down_proj
return self.w2(F.silu(self.w1(x)) * self.w3(x))
```

**DeepSeek V3/V4:** Uses SwiGLU variants with MoE (Mixture of Experts) architecture.

**PaLM (Google):** Uses SwiGLU in its FFN layers.

**The key advantage of SwiGLU over vanilla FFN:**

1. **Expressiveness:** The gating mechanism allows per-feature selective processing. Each hidden dimension can be conditionally activated based on the input, creating richer representations than uniform nonlinearity.

2. **Gradient flow:** The Swish activation provides non-vanishing gradients for negative inputs, unlike ReLU which zeros everything negative. This improves backpropagation dynamics in deep networks.

3. **Smoother optimization:** The non-monotonic Swish function creates a smoother loss landscape compared to ReLU's sharp transition at zero.

4. **Parameter efficiency at iso-compute:** To keep parameter count constant, SwiGLU reduces hidden dimension by ~33% (from 4× to ~2.67× model dim), but consistently outperforms full-size vanilla FFN on benchmarks.

### 4.4 Swish Family and SiLU Clarification

**Important Nomenclature:**
- **Swish:** General family `swish_β(x) = x · σ(βx)`
- **SiLU (Sigmoid Linear Unit):** `swish_1(x) = x · σ(x)` — β=1 case
- **Swishβ=1.702:** Approximately equals GELU (used in some GeGLU contexts)
- **As β → ∞:** Swish converges to ReLU

PyTorch's `F.silu` implements SiLU (Swish with β=1), which is exactly what MindAI's SwiGLU uses.

### 4.5 Comparison: SwiGLU vs GeGLU vs ReGLU

| Variant | Activation | Formula | Properties |
|---|---|---|---|
| GLU | Sigmoid | `σ(xW) ⊗ xV` | Original, saturating gate |
| ReGLU | ReLU | `max(0, xW) ⊗ xV` | Hard gating, sparse |
| GeGLU | GELU | `GELU(xW) ⊗ xV` | Smooth, error-function based |
| **SwiGLU** | **Swish/SiLU** | **Swish(xW) ⊗ xV** | **Self-gating, smooth, unbounded above** |

All variants have 3 weight matrices (W, V, W_2). SwiGLU is the dominant choice in 2024-2025 frontier models due to its combination of smooth gradients, self-gating, and empirical performance.

---

## 5. Code Quality & Modularity Strictness

### 5.1 Metrics

| Metric | Value | Assessment |
|---|---|---|
| **LoC** | 24 lines | ✅ Excellent (target: <100 for simple modules) |
| **Typing** | `dim: int, hidden_dim: int, -> torch.Tensor` | ✅ Complete type hints |
| **Docstring** | Module + class + formula + param count | ✅ Informative |
| **Imports** | `torch`, `nn`, `F` (3-line) | ✅ Minimal, no unused |
| **Bias terms** | All `bias=False` | ✅ Matches Llama standard |
| **Inheritance** | `nn.Module` | ✅ Standard PyTorch pattern |
| **Activation** | `F.silu` | ✅ PyTorch canonical SiLU |
| **Modularity** | Standalone, no cross-file deps | ✅ Drop-in compatible |

### 5.2 Compliance Checklist

- ✅ **Single Responsibility:** `SwiGLU` class does one thing — SwiGLU feedforward
- ✅ **No Bias:** FFN projections are bias-free per SwiGLU spec
- ✅ **Correct Formula:** `down_proj(silu(gate_proj(x)) * up_proj(x))`
- ✅ **Parameter Count:** `3 * dim * hidden` — documented correctly
- ✅ **PyTorch Idioms:** Uses `nn.Linear`, `F.silu`, `super().__init__()`
- ✅ **Strictness Level:** All 3 projections use `bias=False` — strict mode compliant
- ✅ **Module Docstring:** Explains 3-matrix structure and formula

### 5.3 Minor Observations (Non-Blocking)

1. **No `__repr__` override:** Could add `extra_repr` for debugging, but not required for a simple module.

2. **No device-agnostic init check:** The module relies on PyTorch's default `Linear` weight initialization. This is acceptable — weight init is typically handled at the model level.

3. **Activation function location:** The SiLU is applied to `gate_proj(x)` output. This matches the canonical SwiGLU formula where Swish is applied to the gate pathway, not the value pathway.

---

## 6. Actionable Refactored Code (Complete File)

**No refactoring required.** The implementation is correct and follows best practices. The following is the existing file for reference:

```python
"""SwiGLU FFN — V0 default (Llama-style).

Three weight matrices: gate, up, down. No biases.
  out = down( silu(gate(x)) * up(x) )

Param count: dim * hidden + dim * hidden + hidden * dim = 3 * dim * hidden.
For V0 (dim=128, hidden=384): 3 * 128 * 384 = 147,456 per layer.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

---

## References

1. **Shazeer, N.** (2020). "GLU Variants Improve Transformer." arXiv:2002.05202. https://arxiv.org/abs/2002.05202

2. **Dauphin, Y. et al.** (2016). "Language Modeling with Gated Convolutional Networks." arXiv:1612.08083.

3. **Ramachandran, P. et al.** (2017). "Searching for Activation Functions." arXiv:1710.05941.

4. **Hendrycks, D. & Gimpel, K.** (2016). "Gaussian Error Linear Units (GELUs)." arXiv:1606.08415.

5. **Elfwing, S. et al.** (2017). "Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning."

6. **Touvron, H. et al.** (2023). "LLaMA: Open and Efficient Foundation Language Models." Meta AI.

7. **Meta AI.** "Llama model.py FeedForward implementation." https://github.com/meta-llama/llama

8. **Brenndoerfer, M.** (2025). "Gated Linear Units: The FFN Architecture Behind Modern LLMs." https://mbrenndoerfer.com/writing/gated-linear-units-swiglu-transformer-ffn

9. **PyTorch Documentation.** "torch.nn.SiLU." https://docs.pytorch.org/generated/torch.nn.SiLU.html

---

*Report generated: 2026-05-16*
*Researcher: Deep Research Agent for MindAI v2*
*File analyzed: `/home/cachyos/projects/evolutionai/mind/model/ffn/swiglu.py`*
*Compliance status: ✅ PASS*
