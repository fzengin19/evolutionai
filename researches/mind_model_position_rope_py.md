# 🕵️ MindAI v2 Deep Research Report: mind/model/position/rope.py

**File:** `mind/model/position/rope.py` (74 lines)
**Research Date:** 2026-05-16
**Researcher:** Deep Research Agent — MindAI v2

---

## 1. Executive Architectural Verdict

**✅ CORRECT — PASS WITH MINOR OBSERVATIONS**

The implementation is a mathematically faithful, minimalist classic RoPE. The rotation formula is correct, the precomputed cos/sin cache is memory-efficient, and the module correctly implements the `PositionModule` interface with zero learnable parameters as specified. The core rotation math (`q*cos + rotate_half(q)*sin`) is equivalent to the standard 2D rotation block formulation from the original paper. Two minor implementation notes: (1) the `base` frequency is not stored as an instance attribute, making `reallocate()` brittle if called after deserialization with a non-default base; (2) the cos/sin cache is computed in float32 and then cast at runtime — this is actually beneficial for FP16 training as it preserves precision in the lookup tables.

**No refactoring is required** for correctness. The implementation aligns with the Master Plan's §5.1 "klasik rotary, parametre eklemez" (classic rotary, adds no parameters) specification.

---

## 2. Master Plan Alignment Audit

| Criterion | Status | Evidence |
|-----------|--------|----------|
| **§5.1 RoPE classification** | ✅ PASS | Docstring explicitly: "Zero learnable parameters; just cos/sin tables" |
| **No learnable parameters** | ✅ PASS | `self.register_buffer()` for both cos and sin — no `nn.Parameter` |
| **`PositionModule` interface** | ✅ PASS | Inherits `PositionModule`, implements `transform_qk()` and `reallocate()` |
| **`base=10000.0` standard** | ✅ PASS | Uses standard base, aligned with GPT-NeoX/LLaMA family convention |
| **head_dim even-check** | ✅ PASS | `ValueError` raised if `head_dim % 2 != 0` |
| **SkyLadder `reallocate()`** | ⚠️ BUGGY | `base=10000.0` is hardcoded in `reallocate()` — if `__init__` ever uses a non-default `base`, reallocation uses wrong value |

**Compliance: WARN** — The `reallocate()` method hardcodes `base=10000.0` rather than using `self.base`, which is a latent bug if custom base values are ever used. The fix is a one-liner (store `self.base = base` in `__init__`). This does not block V0 since the default base=10000.0 matches the hardcoded value.

**Recommendation:** Add `self.base = base` in `__init__` and replace `base = 10000.0` with `base = self.base` in `reallocate()`.

---

## 3. Hardware & VRAM Optimization (ROCm 7.2 / 8GB FP16)

### VRAM Risk: **LOW**

### Buffer Memory Calculation

For V0 configuration: `n_heads=8`, `max_seq_len=256` (initial), `head_dim=32`:
- `half = 16`; `freqs.shape = (256, 16)`; `cos_cache.shape = (1, 1, 256, 32)`
- Float16 footprint: `1 × 1 × 256 × 32 × 2 bytes = 16 KB` per buffer
- **Total cos+sin: ~32 KB** — negligible at V0 seq_len

For SkyLadder L3 peak (`max_seq_len=2048`, `head_dim=32`):
- `cos_cache.shape = (1, 1, 2048, 32)`; Float16: `1 × 1 × 2048 × 32 × 2 = 128 KB`
- **Total cos+sin: ~256 KB** — still negligible

**Even if head_dim=64 (future width-grow):**
- L3: `cos_cache.shape = (1, 1, 2048, 64)`; Float16: `262,144 × 2 = 512 KB`
- **Total: ~1 MB** — negligible on 8 GB VRAM

### FP16 Numerical Stability

The implementation computes `inv_freq` and `freqs` in **float32**, then:
1. Casts to float16 only at `transform_qk()` runtime via `.to(q.dtype)`
2. Uses `torch.einsum("i,j->ij", t, inv_freq)` — outer product in float32

**Benefit:** The trigonometric lookup tables maintain full float32 precision (24-bit mantissa) during computation. Only the elementwise multiply with Q/K happens in the model dtype (FP16). This ordering is correct and avoids the catastrophic cancellation that can occur when computing `cos/sin` directly in FP16 for large angle arguments (i.e., large positions × low frequencies).

**Known FP16 pitfall (NOT present here):** Computing `θ = base^(2i/d)` in FP16 for large `i` can overflow or lose precision. This implementation uses `torch.arange(0, half) / half` as the exponent — safe for the standard base=10000.0 and head_dim up to 128.

### ROCm 7.2 Compatibility

The code uses only standard PyTorch operations (`torch.einsum`, `torch.cat`, basic arithmetic) with no CUDA-specific intrinsics. No Triton, no FlashAttention, no custom kernels. This is fully portable across ROCm, CUDA, and CPU. The comment in `transform_qk()`: `.to(q.dtype)` ensures the cache is broadcast-compatible regardless of whether the model runs in FP16 or BF16.

---

## 4. Deep Research & Algorithmic Insights

### 4.1 Foundational Paper: RoPE (Su et al. 2021)

> **Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021).** *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864.

**Core idea:** Instead of adding absolute position embeddings to token representations, rotate Q and K vectors by an angle proportional to their absolute position. When the dot product `q_m · k_n` is computed, the absolute positions `m` and `n` cancel algebraically, leaving only the relative distance `m−n` — naturally encoding relative position.

**Key equation (Eq. 11 from paper):** For a 2D rotation block at position `m` with frequency `θ_d`:

```
f(x_m, m) = [cos(m·θ)  -sin(m·θ)] · W · x_m
             [sin(m·θ)   cos(m·θ)]
```

The full d-dimensional vector is split into d/2 pairs, each receiving an independent 2×2 rotation. The resulting dot product is:

```
q_m · k_n = (R_m · W_q · x_m)ᵀ · (R_n · W_k · x_n)
           = xᵀ · W_q · R_(n-m) · W_k · x_n     ← absolute positions cancel
```

**Properties (from paper §3.3):**
- **Sequence length flexibility:** No hard-coded maximum sequence length — the rotation can be computed for any position
- **Decaying inter-token dependency:** Attention weight between tokens decays as their relative distance increases (natural property of trigonometric encoding)
- **Linear self-attention compatibility:** RoPE's multiplicative nature is compatible with linear attention (unlike additive position encodings)

### 4.2 YaRN: Context Window Extension

> **Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2023).** *YaRN: Efficient Context Window Extension of Large Language Models.* arXiv:2309.00071. (ICLR 2024)

**Problem:** RoPE models fail to generalize beyond their trained sequence length. Direct fine-tuning on longer sequences requires too much compute.

**YaRN solution:** Combines NTK-by-parts interpolation + attention temperature scaling:

1. **NTK-by-parts interpolation** — instead of scaling every frequency uniformly by `s = L'/L` (Position Interpolation, Chen et al. 2023), scale low frequencies more and high frequencies less. Dimensions with wavelength `λ << L` (many rotations per context) are left unchanged; dimensions with `λ ≥ L` are interpolated. This preserves high-frequency detail.

2. **Attention temperature scaling** — modify attention softmax from `softmax(q·k / √d)` to `softmax(q·k / (t·√d))`, where `t` is a temperature that can be absorbed into the rotary embeddings by scaling Q and K by `√(1/t)`.

**Key result:** YaRN fine-tuning on <0.1% of original pre-training data achieves context extensions up to 128K tokens, matching or exceeding previous methods at 10× less compute.

**Dynamic-YaRN:** At inference time, adaptively adjust the scale factor `s = l'/L` based on current sequence length — no fine-tuning required, 2× context extension possible.

**MindAI implication:** If SkyLadder L3 (2048) needs to extend beyond training length, YaRN-style scaling could be implemented by storing `original_max_seq_len` and computing a per-dimension scaling factor. However, this is **future work** — V0 starts at seq_len=256 with no near-term extrapolation requirement.

### 4.3 NTK-Aware Scaling (bloc97, 2023)

The precursor to YaRN. Instead of uniform scaling `θ_d → θ_d/s`, perform a base change:

```
b' = b · s^(|D|/(|D|-2))
θ'_d = b'^(-2d/|D|)
```

This spreads interpolation pressure non-uniformly: high frequencies (small `d`) are scaled less than low frequencies (large `d`). Better than Position Interpolation for zero-shot extrapolation, but worse than YaRN with fine-tuning.

**Code Llama (Rozière et al. 2023)** used this technique by directly setting `base=1,000,000` (called "Adjusted Base Frequency" / ABF).

### 4.4 Dynamic NTK (emozilla, 2023)

An inference-time technique: use the scale factor `s = max(1, current_seq_len / trained_seq_len)`. Unlike static PI or NTK-aware, Dynamic NTK degrades gracefully rather than breaking abruptly at the trained length boundary. Can be combined with any of the above methods (Dynamic PI, Dynamic NTK, Dynamic YaRN).

### 4.5 State-of-the-Art Implementations

#### HuggingFace Transformers (LLaMA, Mistral, etc.)

Standard implementation pattern:
```python
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```
Where `rotate_half` = `cat([-x[..., 1::2], x[..., ::2]], dim=-1)` (interleaves negated odd/even elements).

**Difference from MindAI:** HF uses **interleaved** storage (freqs of shape `(seq_len, head_dim//2, 2)` or uses complex number formulation). MindAI uses **contiguous half-block** storage (duplicate the half cos/sin to full head_dim). Both are mathematically equivalent.

#### DeepSeek V3 (arXiv:2412.19437, 2024)

DeepSeek V3 uses **Multihead Latent Attention (MLA)** with **partial RoPE** — RoPE is applied to only a subset of key dimensions (the decoupled `k^R` component), while content dimensions use low-rank compression. This is because RoPE is **not compatible with MLA's joint KV compression** — the rotation matrices cannot be absorbed into the low-rank projection, breaking the compression optimization.

**DeepSeek V3 config:** `rope_theta=10000.0`, standard base with no scaling. `qk_rope_head_dim=64`, `rope_interleave=True`.

**Notable:** DeepSeek V3 RoPE implementation in HF Transformers has an unusual view/transpose block that differs from standard RoPE. The DeepSeek team confirmed this is intentional for MLA layout compatibility but produces different numerical results than other implementations. For MindAI's non-MLA architecture, this is irrelevant.

#### Mistral / Llama Family

Uses standard RoPE with `base=10000.0` to `base=500000` (varies by model). Llama 3.1 increased base to `500000` to better cover long contexts. Mistral 7B uses `base=10000.0` with 32K context.

**RoPE scaling support in HF:** Llama models support `rope_scaling={"type": "linear", "factor": 2.0}` or `{"type": "dynamic", "factor": 2.0}` in their RoPE implementation, which adjusts the frequency computation for extended context.

### 4.6 Length Extrapolation: Why Classic RoPE Struggles

The fundamental issue: for dimension `d` with frequency `θ_d = base^(-2d/d)`, the wavelength is `λ_d = 2π / θ_d`. At position `m`, the angle is `m·θ_d`. When `m·θ_d >> 2π` (i.e., position exceeds one full rotation), the model must extrapolate based on patterns learned from fractional `m·θ_d` values.

At `base=10000`, `d=64`, `max_seq=2048`:
- For `d=32`: `θ_32 = 10000^(-64/64) = 10000^(-1) = 0.0001`; wavelength `λ = 2π/0.0001 = 62,832` tokens — full rotations never occur in training
- For `d=63`: `θ_63 = 10000^(-126/64) ≈ 10000^(-1.97) ≈ 10^(-7.88)`; wavelength `λ ≈ 798` tokens — within training range

**The low-frequency (large `d`) dimensions complete many rotations during training**, and the model learns their periodic structure. High-frequency (small `d`) dimensions barely rotate and are effectively treated as constants. When sequence length exceeds training, **low-frequency dimensions extrapolate** — which they cannot do reliably.

**YaRN's insight:** Don't scale all frequencies uniformly. Keep high-frequency (small `d`) dimensions unchanged (they already barely rotate). Interpolate only low-frequency (large `d`) dimensions where extrapolation is needed.

### 4.7 Partial RoPE (DeepSeek V3 Innovation)

DeepSeek V3 applies RoPE to only `qk_rope_head_dim=64` dimensions out of total `128`-dim queries/keys. The remaining dimensions carry content-only position information via the compressed latent. This is a different design choice — not a generalization of classic RoPE.

**MindAI relevance:** None. MindAI uses classic full RoPE. If MLA is ever adopted as a mutation, this consideration becomes relevant.

---

## 5. Code Quality & Modularity Strictness

| Criterion | Assessment |
|-----------|------------|
| **LoC** | 74 lines — ✅ Well under 800-line soft cap |
| **Type hints** | ✅ `__init__` fully typed, `transform_qk` typed, `_rotate_half` typed |
| **Docstring** | ✅ NumPy-style docstring, cites Su et al. 2021, references Master Plan §5.1 |
| **`__future__` imports** | ✅ `from __future__ import annotations` — Python 3.9+ compatible |
| **Device portability** | ✅ Cache registered on `self.cos_cache.device` in `reallocate()` |
| **Dtype handling** | ✅ Cache computed in float32, cast at runtime via `.to(q.dtype)` |
| **Even head_dim check** | ✅ Explicit `ValueError` with clear message |
| **Persistent buffers** | ✅ `cos_cache` and `sin_cache` are `persistent=False` — not stored in checkpoints (appropriate for cache) |
| **Broadcast-ready cache shape** | ✅ Shape `(1, 1, s, head_dim)` — broadcasts correctly over `(b, h, s, d)` Q/K |
| **Rotation formula** | ✅ Standard: `q*cos + rotate_half(q)*sin` — matches all production implementations |

### One-line Bug in `reallocate()`

```python
# Line 65 in reallocate():
base = 10000.0  # ← hardcoded, should be self.base
```

If `__init__` is called with a non-default `base`, `reallocate()` uses the wrong base. The fix is to store `self.base = base` in `__init__` and use `self.base` in `reallocate()`.

**Severity: LOW** — V0 uses default base=10000.0, so this bug does not manifest. It would only matter if a future mutation or experiment changed the RoPE base frequency.

### Alternative: complex number formulation

Many modern implementations (including HuggingFace) use complex numbers for RoPE:

```python
# Complex number formulation (not used here)
freqs = torch.stack([freqs.cos(), freqs.sin()], dim=-1)  # (seq, half, 2)
freqs = torch.view_as_complex(freqs)                     # (seq, half)
q = torch.view_as_complex(q.view(b, h, s, half, 2)) * freqs
q = torch.view_as_real(q).flatten(-2, -1)
```

MindAI's concatenation approach (`torch.cat([cos, cos], dim=-1)`) is mathematically equivalent but requires more memory (duplication of half-dim). For `head_dim=64`, this is negligible (32 extra values per position). For very large `head_dim` (e.g., 256 in some experiments), the complex formulation would save 2× memory in the cache.

**Recommendation (non-blocking):** Consider the complex number formulation in a future optimization pass if `head_dim` grows large.

---

## 6. Actionable Refactored Code (Complete File)

**No refactoring is strictly required.** The implementation is correct and aligns with the Master Plan. The only recommended improvement is storing `self.base` and using it in `reallocate()`. The complete corrected file with this fix is:

```python
"""RoPE — classic rotary positional embedding (Su et al. 2021).

Rotates Q and K by an angle proportional to their absolute position; relative
position is encoded implicitly via the dot product Q · K^T. Zero learnable
parameters; just cos/sin tables.

Master plan §5.1. Tested for head_dim divisible by 2.
"""
from __future__ import annotations

import torch

from mind.model.position.base import PositionModule


class RoPEPosition(PositionModule):
    def __init__(
        self, n_heads: int, max_seq_len: int, head_dim: int, base: float = 10000.0
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.base = base  # Store for use in reallocate()

        # Precompute the cos/sin lookup tables once.
        half = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t, inv_freq)  # (s, half)
        cos = freqs.cos()
        sin = freqs.sin()
        # Expand to (1, 1, s, head_dim) by duplicating the half block.
        cos = torch.cat([cos, cos], dim=-1)[None, None, :, :]
        sin = torch.cat([sin, sin], dim=-1)[None, None, :, :]
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    def transform_qk(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s = q.shape[-2]
        cos = self.cos_cache[:, :, :s, :].to(q.dtype)
        sin = self.sin_cache[:, :, :s, :].to(q.dtype)
        q_rot = q * cos + self._rotate_half(q) * sin
        k_rot = k * cos + self._rotate_half(k) * sin
        return q_rot, k_rot

    def reallocate(self, new_max_seq_len: int) -> None:
        """SkyLadder Faz 9: rebuild cos/sin tables for the new max seq length."""
        new_max_seq_len = int(new_max_seq_len)
        if new_max_seq_len <= self.max_seq_len:
            return
        self.max_seq_len = new_max_seq_len
        half = self.head_dim // 2
        device = self.cos_cache.device
        dtype = self.cos_cache.dtype
        # Use stored self.base, not hardcoded constant.
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half)
        )
        t = torch.arange(new_max_seq_len, dtype=torch.float32, device=device)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cos = torch.cat([cos, cos], dim=-1)[None, None, :, :].to(dtype)
        sin = torch.cat([sin, sin], dim=-1)[None, None, :, :].to(dtype)
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)
```

### Changes from Original:
1. **Line 24**: `self.base = base` — stores the frequency base for use in `reallocate()`
2. **Line 69**: `self.base ** (...)` instead of hardcoded `10000.0 ** (...)`

---

## Appendix: Literature References

| Paper | Citation | Key Contribution |
|-------|----------|-----------------|
| RoPE | Su et al. 2021, arXiv:2104.09864 | Classic rotary position embedding with relative position via rotation |
| YaRN | Peng et al. 2023, arXiv:2309.00071 (ICLR 2024) | NTK-by-parts + temperature scaling for context extension |
| NTK-aware | bloc97, 2023 (Reddit post) | Non-uniform frequency scaling via base change |
| Dynamic NTK | emozilla, 2023 (Reddit post) | Inference-time adaptive scaling |
| Position Interpolation | Chen et al. 2023 | Uniform frequency scaling + fine-tuning |
| DeepSeek V3 | arXiv:2412.19437, 2024 | Partial RoPE for MLA compatibility |
| Code Llama / ABF | Rozière et al. 2023 | Base=1M for long-context extension |

---

*Report generated by Deep Research Agent — MindAI v2*
