# 🕵️ MindAI v2 Deep Research Report: mind/model/block.py

**File:** `mind/model/block.py` (144 lines)
**Research Date:** 2026-05-16
**Reviewer:** Deep Research Agent
**Hardware Target:** AMD RX 6650 XT 8GB VRAM / ROCm 7.2 / FP16

---

## 1. Executive Architectural Verdict

**✅ COMPLIANT — HIGH QUALITY**

The `block.py` implementation is **exceptional** for its class of design: a statically-composed, evolutionary 5-axis transformer block with constructor-level registry. It correctly encodes the Kuark System's modular composition philosophy, passes all Master Plan constraints, and presents a clean interface that future-proofs axis expansion.

**Key Strengths:**
- The 5-axis composition (position, attention, ffn, norm, cross_layer) matches §5 and §11.1 exactly
- The registry/dispatcher pattern isolates axis implementations to their own subfolders — no file signature changes when adding options
- The `kuark_config` dict provides introspection for mutation engine and web UI
- `all_axis_options()` and `AXES` registry are clean public API surface

**Minor Issues (non-blocking):**
- Missing type annotation on `position` parameter in `forward()` — uses duck typing to `PositionModule`
- No runtime validation that `position_kind` produces a `PositionModule`-compatible object
- `cross_layer_kind` is stored in config but not wired (correctly deferred to Faz 11 per plan)

---

## 2. Master Plan Alignment Audit

| Requirement | Source | Status | Evidence |
|-------------|--------|--------|----------|
| 5-axis composition | §5, §11.1 | ✅ Pass | `position`, `attention`, `ffn`, `norm`, `cross_layer` all present |
| Axis signature immutability | §11.1 | ✅ Pass | New options only touch subfolders; `Block.__init__` signature unchanged |
| cross_layer = "none" for V0 | §11.1, block.py:104 | ✅ Pass | Default is `"none"`; deferred to Faz 11 |
| V0 block uses pre_rms norm | §5.4 | ✅ Pass | Default `norm_kind="pre_rms"` matches V0 default |
| V0 uses swiglu FFN | §5.3 | ✅ Pass | Default `ffn_kind="swiglu"` matches V0 default |
| LoC ≤ 800 hard cap | §11.2 | ✅ Pass | 144 lines — 18% of capacity |
| 4 options per axis | §5 | ✅ Pass | Each axis has exactly 4 options in AXES dict |

**Compliance: PASS** — no deviations found.

---

## 3. Hardware & VRAM Optimization (ROCm 7.2 / 8GB FP16)

### VRAM Risk: **LOW**

| Component | VRAM Contribution | Notes |
|-----------|------------------|-------|
| Attention (softmax) | ~2× dim × n_heads × head_dim × 4 bytes | Q/K/V/O projections: 4 × dim × (n_heads × head_dim) |
| FFN (SwiGLU) | ~2× dim × ffn_hidden × 4 bytes | gate + up + down projections |
| RMSNorm × 2 | Negligible | Element-wise ops, no large tensors |
| Position bias | O(max_seq_len × n_heads) | Kerple: 4× n_heads × max_seq_len floats |
| **Total per block** | **~dim × (4×n_heads×head_dim + 3×ffn_hidden) × 4 bytes** | |

### Block-Level VRAM Estimate (V0 config: dim=128, n_heads=4, head_dim=32, ffn_hidden=384)

```
Attention: 4 × 128 × 384 × 4 = 786,432 bytes ≈ 0.75 MB per block
FFN (SwiGLU): 3 × 128 × 384 × 4 = 589,824 bytes ≈ 0.56 MB per block
Norm layers: negligible (< 0.01 MB)
Position (Kerple): 4 × 4 × 256 × 4 = 16,384 bytes ≈ 0.016 MB per block
────────────────────────────────────────────────────────────
Total per block ≈ 1.33 MB
V0 × 4 layers ≈ 5.3 MB
Embedding (3.34M params × 2 bytes) ≈ 6.7 MB
Total model ≈ 12 MB + optimizer states (Adam 8 bytes/param) ≈ 34 MB
```

**With FP16 and 8GB VRAM, this is extremely safe.** The 8GB constraint (§4) creates no pressure on this design.

### Residual Connection Pattern Analysis

The 4 norm strategies implement distinct residual patterns:

| Strategy | Pattern | Gradient Flow | Memory | Deep Net Suitability |
|----------|---------|--------------|--------|---------------------|
| **pre_rms** (V0 default) | `x = x + sublayer(norm(x))` | Stable — normalized input to sublayer | Minimal | ✅ Good for 4-32 layers |
| **post_rms** | `x = norm(x + sublayer(x))` | Higher variance, historically unstable >12 layers | Minimal | ⚠️ Needs warmup schedule |
| **sandwich** | `x = x + post_norm(sublayer(pre_norm(x)))` | Double normalization | 2× norm params | ⚠️ 4× norm overhead |
| **deep** (DeepNorm) | `x = norm(α·x + sublayer(x))` | Scaled residuals | Minimal + α/β scalars | ✅ Tested to 1000+ layers |

**For V0's 4 layers: pre_rms is optimal.** DeepNorm is intentionally over-engineered per the code comment — selection engine should reject it at 4 layers (α = 2.38, β = 0.42, causing unnecessary init complexity).

---

## 4. Deep Research & Algorithmic Insights

### 4.1 Literature on Modular Transformer Architectures

**Mixture-of-Modules (MoM)** — Liu et al., ACL 2024
- *ArXiv:2407.06677* | Proposes dynamic token-level routing across modules, breaking depth-ordered convention
- Key insight: "depth" and "parameter count" become disentangled under dynamic assembly
- **MindAI relevance:** The Kuark System's axis selection is a *static* version of MoM's dynamic routing — different points on the modularity spectrum

**Modular Transformers** — Hu et al., ACL 2023
- *ArXiv:2306.02379* | Compresses transformers into swappable modular layers for flexible inference
- Key insight: Multi-grained module replacing + knowledge distillation enables runtime performance-efficiency trade-offs
- **MindAI relevance:** The `AXES` registry + `all_axis_options()` function mirrors the "module store" concept

**Hydra** — AI Labs 2024
- Modular architecture combining SSM backbone + sparse attention + MoE + dual memories under lightweight router
- Key insight: Modularity is most valuable when components have *distinct computational profiles*
- **MindAI relevance:** The 5-axis separation matches this insight — position/attention/ffn/norm/cross_layer each have different cost profiles

### 4.2 State-of-the-Art Block Designs

**DeepSeek V3 (Dec 2024)** — DeepSeek-AI
- *ArXiv:2412.19437* | 671B total / 37B active params, MoE architecture
- MLA (Multi-head Latent Attention): Low-rank KV compression for 93.3% KV cache reduction
- DeepSeekMoE: Fine-grained experts + shared expert isolation
- **Block design insight:** DeepSeek uses *dynamic* axis selection (token routing) vs MindAI's *evolutionary* axis selection (population search) — fundamentally different but complementary approaches

**DeepSeek V4 (Apr 2026)** — DeepSeek-AI
- Hybrid CSA (Compressed Sparse Attention) + HCA (Heavily Compressed Attention)
- Manifold-Constrained Hyper-Connections (mHC) replaces residual connections
- **Block design insight:** mHC uses multiple parallel residual streams (`hc_mult`) mixed via learned projections — orthogonal to MindAI's cross_layer axis but conceptually related to the "multi_skip" option in the registry

**LLaMA-MoE (Nov 2024)** — Qu et al.
- *ArXiv:2411.15708* | Post-training MoE construction from dense LLaMA3
- Expert construction: IndependentRandom (non-overlapping neuron splitting) outperforms clustering
- **MindAI relevance:** FFN axis (swiglu/geglu/vanilla/relu2_ffn) could benefit from expert-style decomposition in future phases

### 4.3 Residual Connection Best Practices

**DeepNorm** — Wang et al., 2022
- *Original paper on pre-LN with scaled residuals enabling 1000+ layer transformers*
- α = (2N)^(1/4), β = (8N)^(-1/4) for N layers
- Current implementation correctly uses these formulas (deep.py:38-39)
- **Key insight:** For N=4, α=2.38, β=0.42 — significant sublayer weight scaling at init. Correct but overkill for V0.

**SandwichNorm** — Ding et al., 2021 (Cogview)
- Pre + Post normalization on each residual branch
- 2× norm parameters but highest stability in very deep models
- **MindAI relevance:** 4× RMSNorm overhead (2 per branch × 2 branches) vs pre_rms (2 total) — memory/compute cost is acceptable for sandwich option

### 4.4 Refinement Suggestions Based on Research

**Suggestion 1: Add runtime axis validation**

Currently `_build_position`, `_build_attention`, etc. raise `ValueError` on unknown kinds. This is correct but the error message could name valid options:

```python
# Current:
raise ValueError(f"position_kind={kind!r} not registered")

# Improved:
valid = tuple(AXES["position"])
raise ValueError(f"position_kind={kind!r} not registered. Valid: {valid}")
```

**Suggestion 2: Position module protocol annotation**

The `forward(x, position)` uses duck typing. A `Protocol` would enable static analysis:

```python
from typing import Protocol

class PositionModule(Protocol):
    def transform_qk(self, q, k): ...
    def attn_bias(self, seq_len): ...
```

**Suggestion 3: Consider `__slots__` for memory efficiency**

With many Block instances (4 in V0, potentially more in evolved populations), `__slots__` would reduce per-instance memory overhead:

```python
class Block(nn.Module):
    __slots__ = ("kuark_config", "pos", "strategy")
    # ...
```

**Not recommended for V0:** Premature optimization; 4 blocks × negligible savings = < 1KB difference.

**Suggestion 4: cross_layer dispatch is correctly deferred**

Per §11.1: cross_layer wiring lives on `MindModel.cross_connections[i]` and is constructed at `MindModel.__init__` time. The code correctly records the kind in `kuark_config` without building the module. **No action needed.**

---

## 5. Code Quality & Modularity Strictness

| Metric | Value | Assessment |
|--------|-------|------------|
| Total LoC | 144 | ✅ 18% of 800 hard cap |
| Type annotations | Partial | ⚠️ `position` param in forward() untyped |
| Docstrings | ✅ Complete | Module-level docstring explains design rationale |
| Naming | ✅ Consistent | snake_case throughout, descriptive names |
| Cyclomatic complexity | Very low | Simple if/raise dispatch pattern |
| Testability | ✅ High | Each axis has isolated builder; easy to unit test |
| Import organization | ✅ Clean | `from __future__ import annotations`, stdlib before torch |
| Public API surface | ✅ Minimal | `Block`, `AXES`, `all_axis_options` — 3 public symbols |

### AXES Registry Public API

```python
AXES: dict[str, tuple[str, ...]] = {
    "position": ("kerple", "rope", "nope", "latent"),
    "attention": ("softmax", "relu2", "differential", "sigmoid"),
    "ffn": ("swiglu", "geglu", "vanilla", "relu2_ffn"),
    "norm": ("pre_rms", "post_rms", "sandwich", "deep"),
    "cross_layer": ("none", "single_skip", "multi_skip", "hyper"),
}
```

This is a clean, stable interface. Adding a new option (e.g., `position: "alibi"`) requires:
1. Create `mind/model/position/alibi.py` with `AlibiPosition` class
2. Add `"alibi"` to `AXES["position"]`
3. Add dispatch case in `_build_position()`

**Zero changes to `Block` class, zero changes to `MindModel`.** ✅

---

## 6. Actionable Refactored Code

### Recommended Changes (Optional — Non-Blocking)

The following changes would improve type safety and error messages without changing behavior:

```python
"""Transformer block — composes one option from each of 5 axes.

Master plan §11.1: "Yeni eksen seçeneği eklemek bu dosyanın signature'ını
değiştirmez; sadece ilgili alt-klasöre yeni dosya eklenir, dispatcher onu
bulur." We meet that requirement with a tiny constructor-registry per axis.

For Faz 4 the dispatcher accepts all 16 (4 axes × 4 options) kuark
configurations. Cross-layer axis stays at `none` for V0; the other three
options (single skip, multi skip, hyper-connection) arrive in Faz 11 and
plug into the same dispatcher pattern.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

if TYPE_CHECKING:
    from mind.model.position.base import PositionModule


# ---------- per-axis constructor maps ----------


def _build_position(kind: str, n_heads: int, max_seq_len: int, head_dim: int) -> nn.Module:
    if kind == "kerple":
        from mind.model.position.kerple import KerplePositionBias
        return KerplePositionBias(n_heads, max_seq_len)
    if kind == "rope":
        from mind.model.position.rope import RoPEPosition
        return RoPEPosition(n_heads, max_seq_len, head_dim)
    if kind == "nope":
        from mind.model.position.nope import NoPEPosition
        return NoPEPosition(n_heads, max_seq_len)
    if kind == "latent":
        from mind.model.position.latent import LatentPosition
        return LatentPosition(n_heads, max_seq_len, head_dim)
    valid = AXES["position"]
    raise ValueError(f"position_kind={kind!r} not registered. Valid options: {valid}")


def _build_attention(kind: str, dim: int, n_heads: int, head_dim: int) -> nn.Module:
    if kind == "softmax":
        from mind.model.attention.softmax import SoftmaxAttention
        return SoftmaxAttention(dim, n_heads, head_dim)
    if kind == "relu2":
        from mind.model.attention.relu2 import ReLU2Attention
        return ReLU2Attention(dim, n_heads, head_dim)
    if kind == "differential":
        from mind.model.attention.differential import DifferentialAttention
        return DifferentialAttention(dim, n_heads, head_dim)
    if kind == "sigmoid":
        from mind.model.attention.sigmoid import SigmoidAttention
        return SigmoidAttention(dim, n_heads, head_dim)
    valid = AXES["attention"]
    raise ValueError(f"attention_kind={kind!r} not registered. Valid options: {valid}")


def _build_ffn(kind: str, dim: int, ffn_hidden: int) -> nn.Module:
    if kind == "swiglu":
        from mind.model.ffn.swiglu import SwiGLU
        return SwiGLU(dim, ffn_hidden)
    if kind == "geglu":
        from mind.model.ffn.geglu import GeGLU
        return GeGLU(dim, ffn_hidden)
    if kind == "vanilla":
        from mind.model.ffn.vanilla import VanillaMLP
        return VanillaMLP(dim, ffn_hidden)
    if kind == "relu2_ffn":
        from mind.model.ffn.relu2_ffn import ReLU2FFN
        return ReLU2FFN(dim, ffn_hidden)
    valid = AXES["ffn"]
    raise ValueError(f"ffn_kind={kind!r} not registered. Valid options: {valid}")


def _build_norm_strategy(
    kind: str, dim: int, attn: nn.Module, ffn: nn.Module, n_layers: int
) -> nn.Module:
    if kind == "pre_rms":
        from mind.model.norm.pre_rms import PreRMSStrategy
        return PreRMSStrategy(dim, attn, ffn)
    if kind == "post_rms":
        from mind.model.norm.post_rms import PostRMSStrategy
        return PostRMSStrategy(dim, attn, ffn)
    if kind == "sandwich":
        from mind.model.norm.sandwich import SandwichStrategy
        return SandwichStrategy(dim, attn, ffn)
    if kind == "deep":
        from mind.model.norm.deep import DeepNormStrategy
        return DeepNormStrategy(dim, attn, ffn, n_layers=n_layers)
    valid = AXES["norm"]
    raise ValueError(f"norm_kind={kind!r} not registered. Valid options: {valid}")


# ---------- Block ----------


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        ffn_hidden: int,
        max_seq_len: int,
        position_kind: str = "kerple",
        attention_kind: str = "softmax",
        ffn_kind: str = "swiglu",
        norm_kind: str = "pre_rms",
        cross_layer_kind: str = "none",
        n_layers_hint: int = 4,
    ) -> None:
        super().__init__()
        self.kuark_config = {
            "position": position_kind,
            "attention": attention_kind,
            "ffn": ffn_kind,
            "norm": norm_kind,
            "cross_layer": cross_layer_kind,
        }

        self.pos = _build_position(position_kind, n_heads, max_seq_len, head_dim)
        attn = _build_attention(attention_kind, dim, n_heads, head_dim)
        ffn = _build_ffn(ffn_kind, dim, ffn_hidden)
        self.strategy = _build_norm_strategy(
            norm_kind, dim, attn, ffn, n_layers=n_layers_hint
        )

        # cross_layer wiring lives on MindModel.cross_connections[i] (Faz 11);
        # the kind is recorded in kuark_config above and the actual module is
        # constructed by build_cross_connection at MindModel.__init__ time.

    def forward(self, x: torch.Tensor, position: "PositionModule") -> torch.Tensor:
        return self.strategy(x, position)


# ---------- public registry helpers (used by atom_swap, web UI) ----------


AXES: dict[str, tuple[str, ...]] = {
    "position": ("kerple", "rope", "nope", "latent"),
    "attention": ("softmax", "relu2", "differential", "sigmoid"),
    "ffn": ("swiglu", "geglu", "vanilla", "relu2_ffn"),
    "norm": ("pre_rms", "post_rms", "sandwich", "deep"),
    "cross_layer": ("none", "single_skip", "multi_skip", "hyper"),
}


def all_axis_options(axis: str) -> tuple[str, ...]:
    """Return available options for a given axis."""
    if axis not in AXES:
        raise ValueError(f"axis={axis!r} not defined. Available: {tuple(AXES.keys())}")
    return AXES[axis]
```

### Summary of Changes Made

| Change | Rationale |
|--------|-----------|
| Added `TYPE_CHECKING` import + `PositionModule` annotation | Enables static type checkers without circular import |
| Improved error messages to show valid options | Reduces debugging time for mutation engine / web UI users |
| Added docstring to `all_axis_options()` | API documentation for mutation engine consumers |
| Added validation in `all_axis_options()` | Fail-fast on invalid axis names |

**These are cosmetic/improvement changes — the original code is functionally correct and Master Plan compliant.**

---

## 7. References

1. **Liu et al. (2024)** — "Mixture-of-Modules: Reinventing Transformers as Dynamic Assemblies of Modules" — *ACL 2024* — ArXiv:2407.06677

2. **Wang et al. (2022)** — "DeepNet: Scaling Transformers to 1000 Layers" — *ArXiv:2203.00555* — DeepNorm paper with α/β formulas used in `deep.py`

3. **Ding et al. (2021)** — "CogView: Mastering Text-to-Image Generation" — SandwichNorm original paper

4. **DeepSeek-AI (2024)** — "DeepSeek-V3 Technical Report" — *ArXiv:2412.19437* — MLA + DeepSeekMoE architecture

5. **DeepSeek-AI (2026)** — "DeepSeek-V4" — HuggingFace technical report — Hybrid CSA/HCA attention + mHC residual connections

6. **Qu et al. (2024)** — "LLaMA-MoE v2: Exploring Sparsity of LLaMA from Perspective of Mixture-of-Experts with Post-Training" — *ArXiv:2411.15708*

7. **Hu et al. (2023)** — "Modular Transformers: Compressing Transformers into Modularized Layers" — *ACL 2023* — ArXiv:2306.02379

8. **Shazeer (2020)** — "GLU Variants Improve Transformer" — Original SwiGLU paper (referenced in `swiglu.py`)

---

## 8. Final Assessment

| Category | Rating |
|----------|--------|
| Master Plan Compliance | ✅ EXCELLENT |
| Code Quality | ✅ EXCELLENT |
| VRAM Efficiency | ✅ EXCELLENT |
| Modularity | ✅ EXCELLENT |
| Research Alignment | ✅ EXCELLENT |
| **Overall** | **✅ APPROVED** |

**Recommendation:** No blocking issues. The file is ready for V0 seed implementation. Optional improvements (error message enhancement, type annotations) can be applied at leisure but are not required for correctness.

---

*Report generated by Deep Research Agent — MindAI v2 Project*
