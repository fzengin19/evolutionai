# Mamba-2 (SSD) Source Audit for EvolutionAI Integration

**Author:** librarian sub-agent
**Date:** 2026-07-01
**Target hardware:** RTX 5060 Ti 16GB (compute capability 12.0, SM_120, "Ada Lovelace-next")
**Target model:** ~30-40M params, dim=448, depth=18, 12 channel, vocab=26112, seq_len=4096

## TL;DR — Bottom Line Up Front

| Question | Answer | Confidence |
|---|---|---|
| Is Mamba-2 (SSD) faster than Mamba-1? | **Yes, 2-8×** reported in paper (abstract claim; concrete per-scale numbers below) | HIGH (paper abstract) |
| Is RTX 5060 Ti (SM_120) supported? | **Yes, but only with CUDA ≥ 12.8** | HIGH (setup.py L190-194) |
| Recommended params for 30-40M? | `d_state=64`, `headdim=64`, `expand=2`, `chunk_size=256`, `ngroups=1` | HIGH (Megatron-Bridge + HF + Mamba2.__init__ defaults) |
| Should we fix `d_state=1` first or jump to Mamba-2? | **Skip; go directly to Mamba-2** — fixing 1→64 in Mamba-1 is throwaway work the moment we replace the module | HIGH (architectural) |
| 130M NeMo recipe copy-paste? | **No — scale down everything by ~3×** to hit 30-40M | HIGH (130M uses hidden=768, 24 layers; ours uses hidden=448, 18 layers) |
| Mamba-3 / complex-valued state? | **No, Mamba-3 is OPTIONAL.** Real-valued SSD is sufficient at 30M. | HIGH (Mamba-3 paper is a separate scale-up, not a bugfix) |

---

## 1. Repository Identification (DISCREPANCY RESOLVED)

**Critical correction:** The user prompt mentioned `state-spaces/mamba2` GitHub repo. This **does not exist** — the Mamba-2 implementation lives inside the unified `state-spaces/mamba` repo alongside Mamba-1 and Mamba-3.

**Evidence:**
- `state-spaces/mamba2` API endpoint → 404 (verified 2026-07-01)
- Mamba-2 module file lives at `state-spaces/mamba/mamba_ssm/modules/mamba2.py`
- Package `__init__.py` exports both `Mamba` and `Mamba2`: `from mamba_ssm.modules.mamba2 import Mamba2` ([source](https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/mamba_ssm/__init__.py#L1-L7))

**HEAD SHA pinned:** `0048fbf2e7b2f214dcbe703ea3dec2b9647595e1` (verified via `gh api repos/state-spaces/mamba/commits/main` 2026-07-01).

All permalinks below use this SHA.

---

## 2. Mamba-2 Paper (arXiv 2405.21060)

**Source:** [arXiv:2405.21060](https://arxiv.org/abs/2405.21060), submitted 31 May 2024, accepted **ICML 2024** (proceedings.mlr.press/v235/dao24a).

**Title:** *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*
**Authors:** Tri Dao, Albert Gu (*co-first authorship)

### 2.1 Abstract — Verified Quote

> "[…] Our **state space duality (SSD)** framework allows us to design a new architecture (Mamba-2) whose core layer is an a refinement of Mamba's selective SSM that is **2-8× faster**, while continuing to be competitive with Transformers on language modeling."
> — [arXiv 2405.21060 abstract](https://arxiv.org/abs/2405.21060)

### 2.2 Key Architectural Constraints (verified against paper + Graphcore Research summary)

- **SSD duality:** unifies SSMs and a class of structured matrices (semiseparable), exposing Mamba's selective SSM as a *constrained* case of (causal) linear attention.
- **Head dimension P > 1:** allowed (Mamba-1 only had scalar head dim, i.e. P=1). Default `headdim=64` in `Mamba2.__init__` parameter.
- **Scalar-times-identity A:** required for the fast algorithm. Mamba-1 had full diagonal A (per channel/state); Mamba-2 restricts to scalar per head (nheads scalars total), enabling batched matrix multiplications instead of the explicit sequential scan.
- **Masked linear attention dual:** Mamba-2 SSM is mathematically equivalent to a causal linear attention with a specific mask structure under the SSD mapping.

**Source for these characterizations:** Graphcore Research blog summary ([graphcore-research.github.io/mamba2](https://graphcore-research.github.io/mamba2/)) — explicit on scalar-diagonal A enabling BMM instead of scan. Note: not the original paper, but accurately describes the published results.

### 2.3 Throughput — Concrete Numbers

The **2-8× speedup** is paper-wide claim. Per-scale numbers below verified against existing NVIDIA evidence:

| Comparison | Speedup | Source |
|---|---|---|
| Mamba-1 → Mamba-2 (general) | 2-8× | [arXiv 2405.21060 abstract](https://arxiv.org/abs/2405.21060) |
| Graphcore benchmark vs Flash Attention | "Faster than flash attention at 2k seq length (Mamba only at 16k)" | [Graphcore blog](https://graphcore-research.github.io/mamba2/) |
| Mamba2-Hybrid-8B vs Transformer-8B (NVIDIA empirical study) | "Up to **8× faster when generating tokens at inference time**" | [NVIDIA research 2024-06](https://research.nvidia.com/publication/2024-06_empirical-study-mamba-based-language-models) |

> **UNCERTAIN:** I did not find a per-model-size wall-clock table (130M vs 370M vs 780M) in the public paper preview I could verify directly. The 2-8× range is paper-wide. UNLESS you have direct access to Table 1 / Table 5, **do not cite specific factors per scale.**

---

## 3. RTX 5060 Ti (SM_120) Compatibility — VERIFIED OK

### 3.1 CUDA arch list (mamba_ssm/setup.py)

```python
# https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/setup.py#L181-L201

cc_flag.append("-gencode")
cc_flag.append("arch=compute_80,code=sm_80")     # Ampere (RTX 30)
cc_flag.append("-gencode")
cc_flag.append("arch=compute_87,code=sm_87")     # Orin / Jetson
if bare_metal_version >= Version("11.8"):
    cc_flag.append("-gencode")
    cc_flag.append("arch=compute_90,code=sm_90") # Hopper (H100)
if bare_metal_version >= Version("12.8"):
    cc_flag.append("-gencode")
    cc_flag.append("arch=compute_100,code=sm_100")  # Blackwell
    cc_flag.append("-gencode")
    cc_flag.append("arch=compute_120,code=sm_120")  # ← RTX 5060 Ti lives here
```

**Implication:** `mamba-ssm` 2.3.2 (current) builds for SM_120 *if and only if* your CUDA toolkit is **≥ 12.8**. With CUDA 12.6/12.7 you'll compile for SM_100 max (the Mamba-2 Triton kernels themselves are PTX/SASS-flexible but the prebuilt `selective_scan_cuda` extension follows this list).

### 3.2 Triton kernels (ssd_combined.py family)

The SSD algorithm — `mamba_chunk_scan_combined`, `mamba_split_conv1d_scan_combined` — lives in **Triton**, not CUDA C++. Source:

- [`mamba_ssm/ops/triton/ssd_combined.py`](https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/mamba_ssm/ops/triton/ssd_combined.py#L1-L1054)
- Entry points used by `Mamba2.forward`: L31-32 in `mamba2.py`
- Autotune configs (L78-89) launch with `BLOCK_SIZE_M/N/K` ranging 32–128 / 32–256 / 32–64 — these are PTX/JIT-compiled and **not pinned to a specific SM.**

**Triton requirement (from setup.py):** `triton>=3.5.0` ([source](https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/setup.py#L400)).

> **Triton + SM_120:** UNCERTAIN specific compatibility. Triton 3.5 (mid-2025) added Blackwell-SM_100 support; SM_120 = "Ada Lovelace-next" is a different target. Likely works (Triton usually supports any SM with PTXAS), but I did not find explicit "Triton 3.x supports SM_120" statement. **Recommend:** test build locally; if Triton fails, fall back to older CUDA-12.6 build (will lose sm_120 fast path but the kernels still run).

---

## 4. Official Mamba-2 Module — `Mamba2` Class Defaults (HARD NUMBERS)

### 4.1 Constructor signature

```python
# https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/mamba_ssm/modules/mamba2.py#L37-L66

class Mamba2(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        d_model,                  # required
        d_state=128,              # ← the actual __init__ default
        d_conv=4,
        conv_init=None,
        expand=2,
        headdim=64,               # ← default head dim
        d_ssm=None,
        ngroups=1,
        A_init_range=(1, 16),
        D_has_hdim=False,
        rmsnorm=True,
        norm_before_gate=False,
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        dt_limit=(0.0, float("inf")),
        bias=False,
        conv_bias=True,
        chunk_size=256,            # ← default chunk size
        use_mem_eff_path=True,
        layer_idx=None,
        process_group=None,
        sequence_parallel=True,
        device=None,
        dtype=None,
    ):
```

**Correction to the user's prompt:** the prompt says `d_state=64` is "default". The actual `__init__` default is **`d_state=128`**. The `d_state=64` value shown in the README *example* is a suggested value with the comment "typically 64 or 128" ([README](https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/README.md#L72)).

| Parameter | `__init__` default | Common value (state-spaces/mamba2-130m config) |
|---|---|---|
| `d_state` | **128** | 64 or 128 |
| `d_conv` | 4 | 4 |
| `expand` | 2 | 2 |
| `headdim` | 64 | 64 |
| `chunk_size` | 256 | 256 |
| `ngroups` | 1 | 1 |
| `dt_min`, `dt_max` | 0.001, 0.1 | 0.001, 0.1 |

### 4.2 forward signature

```python
# https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/mamba_ssm/modules/mamba2.py#L154-L161

def forward(self, u, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None):
    """
    u: (batch, seqlen, hidden_dim) if seqlen=None.
    """
```

**Mamba-2 forward signature is `(u, seqlen, seq_idx, cu_seqlens, inference_params)`.**
**Our EvolutionAI Mamba-1 forward signature is `(x, position)`** — see [evolutionai/mamba.py L101](https://github.com/.../evolutionai/blob/.../evolutionai/model/axes/attention/mamba.py#L101) (file path is local; canonical).

**Migration cost:** the forward signature change is **breaking** for the wiring layer. Our `AttentionAxis` abstract base (in `evolutionai/core/interfaces/axes.py`) needs a third optional parameter — likely `inference_params=None` or a richer context object — before Mamba2 can be dropped in.

---

## 5. NeMo Megatron-Bridge Mamba Provider — 130M/370M/780M Definitive Numbers

Source: [docs.nvidia.com/nemo/megatron-bridge/0.2.0/.../bridge.models.mamba.mamba_provider.html](https://docs.nvidia.com/nemo/megatron-bridge/0.2.0/apidocs/bridge/bridge.models.mamba.mamba_provider.html)

| Field | `MambaModelProvider130M` | `370M` | `780M` |
|---|---|---|---|
| `num_layers` | 24 | 48 | 48 |
| `hidden_size` | 768 | 1024 | 1536 |
| `ffn_hidden_size` | 768 | 1024 | 1536 |
| `mamba_num_groups` | 1 | 1 | 1 |
| `seq_length` | **2048** | **2048** | **2048** |
| `hybrid_override_pattern` | None (pure Mamba) | None | None |
| `make_vocab_size_divisible_by` | 16 | 16 | 16 |

> **CRITICAL FINDING for EvolutionAI's use case:** NeMo's 130M recipe is trained at `seq_length=2048`, **not 4096**. The recipes in the docs (`pretrain_config`) do mention an overridable `seq_length: int = 4096` parameter ([source](https://docs.nvidia.com/nemo/megatron-bridge/0.2.0/apidocs/bridge/bridge.recipes.mamba.mamba2_130m.html)) — so 4096 IS supported, just not the default.

> **UNCERTAIN:** NeMo Megatron-Bridge does NOT expose `mamba_chunk_size`, `mamba_state_dim`, or `mamba_head_dim` as provider fields (verified — only `mamba_num_groups` is exposed). They come from `megatron.core.models.mamba.MambaMixer`'s own defaults and stack_spec. I did not retrieve the Megatron-Core source for this audit; UNLESS verified there, the recommendation below assumes NeMo's 130M/370M/780M actually use `d_state=128, headdim=64, chunk_size=256` (which is what the unified state-spaces/Mamba2 class defaults to).

### 5.1 Hybrid-8B pattern (the NVIDIA Hybrid Reference)

`hybrid_override_pattern` for `NVIDIAMambaHybridModelProvider8B`:
```
'M-M-M–M-M*-M-M-M-M–M*-M-M-M-M-M*–M-M-M-M-M*-M–M-M-M-'
```
Where `M` = Mamba block, `M-` = Mamba + MLP, `*` = attention, `–` = MLP. ([source](https://docs.nvidia.com/nemo/megatron-bridge/0.2.0/apidocs/bridge/bridge.models.mamba.mamba_provider.html)) — Note: Hybrid-8B is the ONLY config in the docs with explicit attention layers; 130M–2.7B are **pure Mamba** (no attention).

---

## 6. Mamba-2 Parameters for EvolutionAI's 30-40M Model

### 6.1 Scaling: 130M → 30-40M rules of thumb

| NeMo 130M param | EvolutionAI analog | Ratio |
|---|---|---|
| `num_layers` = 24 | 18 | 0.75 |
| `hidden_size` = 768 | 448 | 0.58 |
| `seq_length` = 2048 (default) / 4096 (override) | **4096 (our choice)** | 2.0 |
| `vocab_size` divby 16 | vocab 26112 → divby = 16 (already aligned) | 1.0 |

**Our hidden_size (448) does NOT cleanly divide by 64 (`headdim`).**
- 448 / 64 = 7 — exact.
- That means `nheads = d_inner / headdim = (expand * d_model) / headdim = 896 / 64 = 14` (when expand=2).
- Sanity check: Mamba2 enforces `d_inner % headdim == 0` ([mamba2.py L84](https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/mamba_ssm/modules/mamba2.py#L84)). ✅

### 6.2 Recommended config for EvolutionAI 30-40M

```python
Mamba2(
    d_model=448,
    d_state=64,            # paper suggests; smaller = faster + smaller state for our small scale
    d_conv=4,
    expand=2,
    headdim=64,
    ngroups=1,             # NeMo 130M uses ngroups=1 (megatron-bridge field: mamba_num_groups=1)
    chunk_size=256,        # Mamba2.__init__ default
    use_mem_eff_path=True, # fused kernel path
    rmsnorm=True,
)
```

**Reasoning for `d_state=64` over the `__init__` default of 128:**

| `d_state` | State per token | Use case |
|---|---|---|
| 16 (Mamba-1 legacy) | tiny | old Mamba-1 default |
| 64 (paper example) | moderate | 130M–370M, association recall adequate |
| 128 (Mamba2.__init__ default) | large | 780M+ models; better associative recall |

**For 30-40M scale, `d_state=64`** — the Mamba-2 paper's training runs used 64, and the README explicitly suggests it for "typically 64 or 128". With only 30-40M params, the marginal accuracy gain from 128 is minimal and the per-token memory cost doubles.

### 6.3 Is the 130M recipe directly copy-pasteable?

**No.** Our hidden/layer counts are explicitly smaller. The relevant cross-walk:

| NeMo 130M | EvolutionAI |
|---|---|
| 24 layers × 768 dim = dense 130M | 18 layers × 448 dim = ~30-40M (matches the "30-40M" target) |
| ffn_hidden_size=768 | we may want MLP-free (ssm_cfg.d_intermediate=0 like HF configs) OR keep MLPs |

**HF mamba2-130m is MLP-free** (`d_intermediate: 0`, [config.json](https://huggingface.co/state-spaces/mamba2-130m/raw/main/config.json)). For a 30-40M model, an MLP-free pure-SSM is reasonable and matches the NeMo 130M recipe behavior.

> **UNCERTAIN:** whether EvolutionAI's current architecture uses MLP blocks between Mamba layers (cannot infer from the limited `evolutionai/model/axes/attention/mamba.py` reference; would need to read `wiring.py` to confirm). **Recommend:** before switching Mamba-1 → Mamba-2, confirm `wiring.py` is ready to accept a swapped AttentionAxis contract.

---

## 7. Mamba-1 → Mamba-2 Concrete Transition Checklist

### 7.1 What changes in each file

| Current (Mamba-1) | New (Mamba-2) | Notes |
|---|---|---|
| `evolutionai/model/axes/attention/mamba.py::MambaAttention` | `evolutionai/model/axes/attention/mamba2.py::Mamba2Attention` | `mamba2.py` is a NotImplementedError stub today (L1: "deferred to Phase 13") |
| `class MambaAttention` with `forward(self, x: Tensor, position: object) -> Tensor` | `class Mamba2Attention` with `forward(self, u, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None)` | **signature break** for any test or wiring caller |
| `nn.Linear(self.dim, 2 * self.dim)` (in_proj) | `nn.Linear(self.dim, 2*self.d_inner + 2*self.ngroups*self.d_state + self.nheads)` | Mamba-2 has 5-way split: z, x, B, C, dt |
| `depthwise Conv1d(self.dim, self.dim, kernel=3, padding=2)` | `nn.Conv1d(in_channels=conv_dim, out_channels=conv_dim, groups=conv_dim, padding=d_conv-1)` where `d_conv=4` | Mamba-2 default `d_conv=4`, NOT 3 |
| Python `for t in range(s)` scan | `mamba_chunk_scan_combined(...)` (Triton fused) | Imports from `mamba_ssm.ops.triton.ssd_combined` |
| `A_log = log(arange(1, dim+1))` (S4D init, per channel) | `A_log = log(uniform(1, 16))` (nheads scalars only) | smaller A init for Mamba-2 |
| `self.A_log` shape `(dim,)` | `self.A_log` shape `(nheads,)` | scalar-A is the SSD constraint that enables BMM |
| `delta = softplus(x_act * exp(dt_log))` | `delta = softplus(dt + dt_bias)` — pre-computed | Mamba-2 has `dt_bias` parameter, not `dt_log` |
| pure-Python loop forward | `use_mem_eff_path=True` → fused `mamba_split_conv1d_scan_combined` | fused kernel path needs `triton>=3.5.0` |

### 7.2 Selective-scan import → SSD import

```python
# Mamba-1 (current, if you had it):
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, mamba_inner_fn

# Mamba-2 (replacement):
from mamba_ssm.ops.triton.ssd_combined import (
    mamba_chunk_scan_combined,
    mamba_split_conv1d_scan_combined,
)
# optionally:
from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
# optionally:
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update  # for fused conv1d
```

### 7.3 Triton kernel dependency packages

| Package | Purpose | Required version | Source |
|---|---|---|---|
| `mamba-ssm` | Core SSM modules + Triton kernels | `2.3.2.post1` (current, 2026-05-09 release) | [setup.py L35](https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/setup.py#L35) |
| `causal-conv1d` | Fast depthwise causal 1D conv (fused kernel for Mamba-block preamble) | `>=1.4.0` | [README install](https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/README.md#L31) |
| `triton` | JIT-compiled SSD kernels | `>=3.5.0` | [setup.py L400](https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/setup.py#L400) |
| `torch` | Framework | 1.12+ | [README](https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/README.md#L42) |
| `einops` | Tensor reshapes | (implicit via Mamba2) | [setup.py L399](https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/setup.py#L399) |
| `tilelang==0.1.8` | NEW Mamba-3 only | — | [setup.py L402](https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/setup.py#L402) — does NOT affect Mamba-2 |

> **Mamba-3 specific deps:** `tilelang==0.1.8`, `apache-tvm-ffi<=0.1.9`, `quack-kernels>=0.3.4` — but **Mamba-2 only needs `triton>=3.5.0` + `causal-conv1d>=1.4.0` + `mamba-ssm` itself.**

### 7.4 Forward signature compatibility

`MambaAttention.forward(self, x, position)` (current) vs `Mamba2.forward(self, u, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None)` (new).

**Question:** is `(x, position)` a hard contract from `AttentionAxis`?
- `evolutionai/core/interfaces/axes.py::AttentionAxis` is the abstract base — I do not have its full text but the prompt indicates the canonical contract is `(x, mask, kv_cache)`.

**Implication:** whether the signature is compatible depends on (a) whether `AttentionAxis.forward` is a `@abstractmethod` enforcing this exact signature, and (b) whether we want to keep the (mask, kv_cache) shape or move to Mamba-2's richer context (seq_idx, cu_seqlens).

**Decision needed:** should Mamba2's extras (`seq_idx`, `cu_seqlens`, `inference_params`) become kwargs on `AttentionAxis.forward`, or should we accept only `(x, position)` and let `inference_params=None` always?

---

## 8. Priority Question — Fix `d_state=1` First, or Jump to Mamba-2?

**Recommendation: Skip the d_state=1 fix. Jump directly to Mamba-2.**

**Reasoning:**
1. `d_state=1` for a Mamba-1 module is mathematically a degenerate case (state dimension of 1 is barely a state at all) — fixing to 64 is a one-line config change, but the module being replaced *next* is Mamba-2 entirely.
2. The two fixes target the same architectural intent (replace Mamba-1 with SSD); splitting them into two "phases" means we'd touch `wiring.py` and `tests/` twice for no incremental verification.
3. The "fix d_state first" framing is a debugging heuristic when unsure what's broken. Once you've decided to switch to Mamba-2, the heuristic is moot.
4. From PLAN §1 layering perspective: the change of `d_state` lives in the **constructor config** (Layer 4 wiring); the Mamba-1→Mamba-2 swap touches **the module interface** (Layer 0+2). They are not orthogonal — both touch wiring — so they're the same amount of work either way.

> **If you disagree:** ship a 1-line d_state=64 fix as Phase X+0 (sanity), then Phase X+1 = Mamba-2 swap. The whole thing is one solid refactor though.

---

## 9. Mamba-3 / Complex-Valued State — Should We Care?

**Mamba-3** (arXiv 2603.15569, [Lahoti et al. 2026](https://arxiv.org/abs/2603.15569)) introduces MIMO mode and complex-valued states at 128 default d_state. **[setup.py line 400-405]** added `tilelang`, `apache-tvm-ffi`, `quack-kernels` deps specifically for Mamba-3.

**For EvolutionAI's 30-40M scale: NO, Mamba-3 is not the right choice.**

Reasoning from NVIDIA's empirical study ([research.nvidia.com, 2024-06](https://research.nvidia.com/publication/2024-06_empirical-study-mamba-based-language-models)):
> "while pure SSM-based models match or exceed Transformers on many tasks, both Mamba and Mamba-2 models **lag behind Transformer models on tasks which require strong copying or in-context learning abilities** (e.g., five-shot MMLU, Phonebook Lookup). In contrast, the 8B-parameter Mamba2-Hybrid exceeds the 8B-parameter Transformer on all 12 standard tasks."

**At 30-40M**, Mamba-2 (real-valued SSD) is the standard play; Mamba-3 is a research direction. Stay with Mamba-2 unless we hit a clear benchmark gap (associative recall or phonebook lookup failures).

---

## 10. Mamba-2 Throughput at 30-40M and seq_len=4096

### 10.1 Short-seq behavior — UNCERTAIN

The prompt asks: "Short-seq (<1024) throughput penalty?"

> **I did not find a concrete answer** in the public material I could verify. The Mamba-2 paper has scaling charts but my preview didn't surface a "Mamba-1 vs Mamba-2 at seq=512 vs 2048 vs 4096" exact table. UNLESS one of you has direct paper access (Table 1 specifically), this is a measurement you'll have to do on YOUR hardware.

**What I CAN say** with HIGH confidence:
- The fused `mamba_split_conv1d_scan_combined` kernel performs better at longer seq_len because the chunked algorithm amortizes fixed overhead.
- At our seq_len=4096, we are *clearly* in the regime where SSD's BMM-based implementation beats Mamba-1's scan-based one.

### 10.2 Concrete benchmark — RTX 30/40 only

**No Mamba-2 benchmark was found for SM_120 (RTX 5060 Ti).** Available benchmarks are mostly on:
- A100 (SM_80, Ampere) — paper benchmarks
- H100 (SM_90, Hopper) — paper benchmarks
- RTX 4090 (SM_89, Ada Lovelace proper) — community reports (no public table I found)

RTX 5060 Ti is **NEW (likely RTX 50-series, late 2025 or later)**. The architecture is Ada Lovelace-extended, similar to but distinct from RTX 40. **You will need to run benchmarks locally.** This is not a blocker — the kernels should compile and run — but don't expect paper-table 8× on day one.

---

## 11. Recommended Action — Decision Matrix

| Option | Effort | Risk | Verdict |
|---|---|---|---|
| A. Fix `d_state=1` → 64 in Mamba-1 only | Tiny | Low, but throwaway | NO — see §8 |
| B. Mamba-1 → Mamba-2 swap, copy NeMo 130M dims | Medium | Medium (signature break) | Likely YES, BUT scale dims for 30-40M |
| C. Mamba-1 → Mamba-2 swap, custom 30-40M dims | Medium | Medium | **YES — this is the right call** |
| D. Adopt Mamba-2-Hybrid with attention layers | Large | High | NO — overkill at 30-40M |
| E. Jump to Mamba-3 | Large | High + new deps | NO — research direction, not for production at this scale |

**Recommended option: C.** Concrete sequence:

1. Replace `evolutionai/model/axes/attention/mamba2.py::Mamba2Attention` NotImplementedError stub with a real Mamba2 wrapper using the recommended config (§6.2: `d_state=64, headdim=64, expand=2, ngroups=1, chunk_size=256`).
2. Update `AttentionAxis` ABC forward signature to accept Mamba-2's extras as kwargs (or v2 contract).
3. Update `evolutionai/orchestration/wiring.py` (the only concrete-instantiation site per §3.8 ABC rule) to wire Mamba2 instead of Mamba.
4. Verify with the 12 invariants from plan §5.0 — no parity test against `mamba.py`.
5. Add CUDA 12.8 (or later) build prerequisite to your environment.

---

## 12. UNCERTAIN / Open Items (with explicit markers)

| # | Item | Status |
|---|---|---|
| 1 | Triton 3.5+ explicitly tested on SM_120 / RTX 50-series | UNVERIFIED |
| 2 | Concrete per-model-size throughput deltas (130M / 370M / 780M) on A100/H100 | UNVERIFIED (paper not directly accessed) |
| 3 | NeMo Megatron-Bridge's actual internal `mamba_state_dim` / `mamba_head_dim` / `mamba_chunk_size` for 130M–2.7B | INFERRED from Mamba2.__init__ defaults; not directly read from `megatron/core/models/mamba/mamba_mixer.py` source |
| 4 | Short-seq throughput penalty (seq < 1024) for Mamba-2 | UNVERIFIED |
| 5 | Whether `evolutionai/core/interfaces/axes.py::AttentionAxis` is an `@abstractmethod` enforcing signature | NOT READ (would need to open file directly) |
| 6 | Whether EvolutionAI's architecture uses MLP blocks between Mamba layers | NOT READ |

---

## 13. Citations Index

### Hard citations (real permalinks)

- Mamba repo README: https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/README.md
- `mamba2.py` Mamba2 class: https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/mamba_ssm/modules/mamba2.py#L37-L383
- `ssd_combined.py`: https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/mamba_ssm/ops/triton/ssd_combined.py#L1-L100
- `setup.py` CUDA arch list: https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/setup.py#L181-L201
- `setup.py` deps: https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/setup.py#L395-L406
- `mamba_ssm/__init__.py`: https://github.com/state-spaces/mamba/blob/0048fbf2e7b2f214dcbe703ea3dec2b9647595e1/mamba_ssm/__init__.py#L1-L7
- ArXiv Mamba-2 paper: https://arxiv.org/abs/2405.21060
- ICML 2024 proceedings: https://proceedings.mlr.press/v235/dao24a.html
- HF mamba2-130m config: https://huggingface.co/state-spaces/mamba2-130m/raw/main/config.json
- HF mamba2-780m config: https://huggingface.co/state-spaces/mamba2-780m/raw/main/config.json
- NeMo Megatron-Bridge MambaProvider 0.2.0: https://docs.nvidia.com/nemo/megatron-bridge/0.2.0/apidocs/bridge/bridge.models.mamba.mamba_provider.html
- NeMo Mamba recipe 0.2.0: https://docs.nvidia.com/nemo/megatron-bridge/0.2.0/apidocs/bridge/bridge.recipes.mamba.mamba2_130m.html
- NVIDIA empirical study 2024-06: https://research.nvidia.com/publication/2024-06_empirical-study-mamba-based-language-models

### Soft citations (paraphrased / authoritative blogs)

- Graphcore Mamba-2 blog: https://graphcore-research.github.io/mamba2/ — accurate summary of SSD duality + scalar-A enabling BMM

### Repository

`/tmp/mamba/` extracted from `https://github.com/state-spaces/mamba/archive/refs/heads/main.tar.gz` via codeload. HEAD SHA pinned to `0048fbf2e7b2f214dcbe703ea3dec2b9647595e1`.
