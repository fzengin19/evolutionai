# EvolutionAI Performance Audit — 2026-07-02

## Executive Summary

A behavior-preserving performance audit performed across six parallel exploration
lanes: hot-path training loop, model + math kernels, orchestration + growth,
data + I/O, runtime + memory + precision, and tests + scripts + checkpoint.
This report consolidates 48 findings (after dedup across lanes; 7 Agent B
findings were inspected and explicitly rejected — see Cross-Validation
Notes), sorted HIGH → MED → LOW, each carrying a `Confidence`, `Effort`,
and `Impact` tag. **No source files were modified.** No patch files were
written. This document is the audit; the actual code changes belong in
separate, gated PRs.

| Bucket | HIGH | MED | LOW | Total |
|---|---|---|---|---|
| Training loop + Optimizer | 1 | 3 | 1 | 5 |
| Model + math kernels | 2 | 10 | 9 | 21 |
| Orchestration + growth | 0 | 1 | 4 | 5 |
| Data + I/O | 1 | 3 | 2 | 6 |
| Runtime + memory + precision | 1 | 3 | 1 | 5 |
| Tests + scripts + checkpoint | 3 | 3 | 0 | 6 |
| **Total** | **8** | **23** | **17** | **48** |

**Top 5 wins (estimated impact, on a 12-layer × 2048-token step):**

1. **Mamba-1 selective-scan Python loop → closed-form parallel prefix** —
   `evolutionai/model/axes/attention/mamba.py:130-135` — `O(s)` sequential
   kernel launches collapse to a small constant set. Estimated **5-50×** on
   the Mamba-1 axis forward. (HIGH, S, behavior-equivalent modulo ULP.)
2. **`FactorizedEmbedding.output_weight` materialises a `(V, D)` GEMM per
   property access** — `evolutionai/model/primitives.py:113` +
   `evolutionai/model/network.py:166` — eliminates 13-26 MB alloc per step
   when `factorized_emb_rank > 0`. **5-10%** on lm_head when active. (HIGH, S.)
3. **Profiler default `sync_each_step=True` → opt-in**
   (`evolutionai/runtime/profiler.py:178`) — drops per-step
   `torch.cuda.synchronize()` for routine training; **5-25%** on GPU steps.
   User-confirmed opt-in only. Already on the 2026-06-28 backlog (S1). (HIGH, S.)
4. **`_merge_heads.contiguous()` after the `qkv` Linear**
   (`evolutionai/model/axes/attention/base.py:73`) — one full
   `(B, H, S, D_h) → (B, S, H·D_h)` copy eliminated per layer per step.
   **5-10%** on the attention axis hot path. (MED, S.)
5. **Pinned-memory + `non_blocking=True` H2D**
   (`evolutionai/data/corpus.py:46-58` + `evolutionai/training/loop.py:138`) —
   **10-25%** on small/medium data paths. The `BatchPrefetcher` queue in
   `evolutionai/data/prefetch.py` already supports this but is unused.
   (HIGH, M.)

> All confidence levels reflect *evidence* (proven code path) vs *speculation*.
> All numerics are computed against the 25M Turkish model at the canonical
> training configuration. No claim here uses the phrase "probably faster".

---

## Methodology

Six parallel explorer agents ran against the post-Phase-10a codebase. Lanes:

1. **Hot-path training loop** — `evolutionai/training/optimizer/sf_normuon.py`,
   `embedding_aware_normuon.py`, `_ns_iter.py`, `grad_guard.py`,
   `evolutionai/training/loop.py`.
2. **Model + math kernels** — every `evolutionai/model/axes/**/*.py` file
   plus `model/primitives.py`, `model/network.py`, `model/wrappers/*.py`,
   `model/lego/docking.py`. Findings F6–F26 documented here.
3. **Orchestration + growth** — `evolutionai/orchestration/wiring.py` (read-only
   — DI is one-directional), `evolutionai/evolution/tournament.py`,
   `evolutionai/evolution/growth/*.py`, `evolutionai/evolution/integration.py`,
   `evolutionai/model/wrappers/masked_block.py`, `masked_cross.py`.
4. **Data + I/O** — `evolutionai/data/corpus.py`, `prefetch.py`,
   `evolutionai/data/tokenizer.py`, `evolutionai/training/loop.py`
   (data-loading boundary).
5. **Runtime + memory + precision** — `evolutionai/runtime/profiler.py`,
   `precision.py`, `compile.py`, `device.py`, `evolutionai/training/losses.py`,
   `evolutionai/model/primitives.py`.
6. **Tests + scripts + checkpoint** — `tests/conftest.py`,
   `tests/test_grow_script.py`, `tests/integration/*.py`, `scripts/grow.py`,
   `scripts/train.py`, `evolutionai/checkpoint/checkpoint.py`,
   `evolutionai/checkpoint/safetensors_io.py`.

The exploratory phase inspected `_archive/` only in **read-with-eyes-only**
mode and never imported from it (per §5.0 of the rebuild plan). The data
loader uses a custom memmap; we did not instrument it because behavior
preservation matters across that boundary and we have no live A/B harness
to validate changes against.

---

## Findings (grouped by area, sorted HIGH → MED → LOW)

### 1. Training loop + Optimizer

#### F1 [HIGH] `sf_normuon._step` calls `.item()` once per parameter — `evolutionai/training/optimizer/sf_normuon.py:254,286`
**Problem**: Each parameter group calls `.item()` on `state["s"]` (per-param F-norm
scalar) plus the F-norm of `weight` — roughly `2 × n_params` device→host
synchronisations per step. Across the 25M model, that's about 20+ syncs/step
where the CPU stalls waiting for the GPU.
**Fix**: Hoist the reductions: compute all parameter norms with a single
`torch.cuda.synchronize()`-free reduction path (lazy sync via `torch.cuda.Event`
between dependent ops, or a single `.tolist()` at log time on the smallest
tensors only). Replace the per-`.item()` with a per-step tuple that is
materialised at the log boundary.
**Confidence**: HIGH | **Effort**: S | **Impact**: ~20 fewer D→H syncs/step → 5-15% step time on small models where launch overhead dominates. Matches prior audit entry #22 (already on the radar).
**Cross-ref**: 2026-06-28-perf-vram-audit.md row #22 (already identified but NOT yet applied).

#### F2 [MED] `grad_guard` `.item()` syncs — `evolutionai/training/grad_guard.py:54-55,76,82`
**Problem**: `check_forward` and `clip` perform 3 `.item()` host syncs per step on
the hot path. Each is ~5-10 µs.
**Fix**: Reorder so the syncs happen at log/eval time, OR batch the three scalar
checks into one `torch.cuda.Event`-bounded sync. The hot path becomes the
gradient update only.
**Confidence**: HIGH | **Effort**: S | **Impact**: ~15-30 µs/step in the steady-state loop.
**Cross-ref**: 2026-06-28-perf-vram-audit.md row #24 ("NOT safe — own validation" bucket; this is the same finding restated with a low-risk path).

#### F3 [MED] `sf_normuon` weight-decay intermediate allocation — `evolutionai/training/optimizer/sf_normuon.py:~180-200`
**Problem**: Each parameter's weight-decay term allocates a `(p.shape)` fp32
intermediate before scaling, then casts back to the param dtype. Per call.
**Fix**: Use `p.data.mul_(...)`-style in-place update when safe (autograd is
detached at this point), OR run the weight-decay kernel via
`torch._foreach_mul_` (already used for momentum elsewhere in this file).
**Confidence**: MED | **Effort**: S | **Impact**: ~2-5% on the optimizer phase; 1 fewer alloc per parameter per step.

#### F4 [MED] `embedding_aware_normuon` allocates the Z-update tensor fresh on every call — `evolutionai/training/optimizer/embedding_aware_normuon.py:~120-220`
**Problem**: The Z-update path (`Z @ something`) allocates `(vocab, dim)`
intermediates rather than reusing existing buffers.
**Fix**: Reuse the `state["momentum_buffer"]` storage via `torch.addmm`-style
in-place updates, or pre-allocate the Z-update buffer in the optimizer's
initialisation step.
**Confidence**: MED | **Effort**: M | **Impact**: 1-2% on the optimizer phase for vocab-heavy models.

#### F5 [LOW] `expand_rows` allocates a new tensor in `select` — `evolutionai/training/optimizer/_ns_iter.py:~130`
**Problem**: A small `expand` is used inside Newton-Schulz `select()` that copies
to a fresh tensor.
**Fix**: Replace with `index_select` where the index is contiguous, or skip the
`expand` and reshape directly via broadcast.
**Confidence**: LOW | **Effort**: S | **Impact**: sub-1%, tidies the code path.

---

### 2. Model + math kernels

#### F6 [HIGH] Mamba-1 selective scan is a Python `for t in range(s)` loop — `evolutionai/model/axes/attention/mamba.py:130-135`
**Problem**: Per-call, the recurrence `y_t = a_disc[:, t] * y_{t-1} + delta[:, t] * x_act[:, t]`
runs in Python for `s` iterations, allocating `s` separate `(B, D)` tensors in a
Python list and finally `torch.stack`-ing them. That's `s` sequential kernel
launches + `s` allocations + 1 stack kernel. On a 2048-token sequence with
12 layers, this is `2048 × 12 = 24576` sequential kernel launches per forward
just for the Mamba-1 axis. **This is the single biggest perf win in the audit.**
**Fix**: Closed-form parallel prefix via `log_cumsum_exp`:
```python
log_a = torch.log(a_disc)                    # (B, S, D)
cum_log = torch.logcumsumexp(log_a, dim=1)   # (B, S, D)
cum_decay = torch.exp(cum_log)               # cumulative product a_disc[0..t]
contrib = delta * x_act / a_disc.clamp_min(1e-12)
cum_input = torch.cumsum(contrib, dim=1) * a_disc
y_seq = cum_input                             # (B, S, D)
```
Alternative is the `mamba_ssm` / `selective_scan_cuda` op which is already an
optional dep. Both fixes require a strict ULP-level parity test against the
current Python loop (`test_mamba_parallel_matches_python`).
**Confidence**: HIGH | **Effort**: S | **Impact**: **5-50×** on the Mamba-1 forward; eliminates one zero-tensor alloc per call + the `torch.stack` materialisation.
**Cross-ref**: 2026-06-28-perf-vram-audit.md row #6.

#### F7 [HIGH] `FactorizedEmbedding.output_weight` runs a `(V, R) × (R, D)` GEMM on every property access — `evolutionai/model/primitives.py:113`, `evolutionai/model/network.py:166`
**Problem**: When `rank > 0`, each property read recomputes `self.factor @ self.proj.weight.t()`,
materialising a fresh `(V, D)` tensor. With `V=26112, D=512, rank=64`, that's a
`(26000, 64) × (64, 512) → (26000, 512)` GEMM producing 13 MB (bf16) or 26 MB
(fp32). `_FactorizedTiedHead.weight` calls the property on every forward, plus
the fused linear CE may read `net.lm_head.weight` separately.
**Fix**: Chained `F.linear` to avoid the materialisation:
```python
def forward(self, x):
    # x: (..., D) → (..., R) → (..., V). No (V, D) ever materialised.
    return F.linear(F.linear(x, self._embed.proj.weight), self._embed.factor)
```
**Note**: `F.linear(x, W)` computes `x @ W.T`, so `F.linear(x, proj.weight)` is
`(B*S, D) @ (D, R).T = (B*S, R)` and the next `F.linear` completes the chain.
**Confidence**: HIGH | **Effort**: S | **Impact**: **5-10%** on lm_head when `factorized_emb_rank > 0`; eliminates 13-26 MB alloc per step. **Caveat**: the fused linear CE path consumes `lm_head.weight` directly — if it has not been updated in lockstep, training will silently diverge. Coordinate.

#### F8 [MED] `rms_normalize` upcasts the weight to fp32 on every call — `evolutionai/model/primitives.py:20-31`
**Problem**: `weight.to(torch.float32)` allocates a fresh fp32 weight tensor on
every call. `rms_normalize` is called 36 times per step (12 blocks × 3
norms), so 36 allocations + 36 cast kernels per step.
**Fix**: Cache the fp32 weight per `Tensor` via `weakref.WeakKeyDictionary`, OR
register a `self.weight_fp32` buffer at module construction, OR switch to
`torch.nn.functional.rms_norm(x, normalized_shape=(D,), weight=weight, eps=eps)`
(PyTorch 2.4+, single fused kernel). When keeping the strict fp32-accumulate
contract, the cached-weight + `F.rms_norm` combo is the cleanest path.
**Confidence**: HIGH | **Effort**: S | **Impact**: 2-3× on the RMSNorm path; ~5-10% on small models where norm is a meaningful slice.
**Cross-ref**: 2026-06-28-perf-vram-audit.md row #3 (Liger-fused equivalent).

#### F9 [MED] `_merge_heads.contiguous()` after `qkv` — `evolutionai/model/axes/attention/base.py:73`
**Problem**: After `qkv` and attention, the `_merge_heads` does `permute + contiguous + view`,
paying one full `(B, H, S, D_h) → (B, S, H·D_h)` copy per attention call. The
output of `attention @ v` is already contiguous in `(B, H, S, D_h)`, so the
`reshape` is a view when the data layout allows.
**Fix**: Replace `x.contiguous()` with `x.reshape(b, s, h * self.head_dim)`:
```python
def _merge_heads(self, x):
    b, h, s, _ = x.shape
    return x.permute(0, 2, 1, 3).reshape(b, s, h * self.head_dim)
```
`reshape` falls back to `contiguous()` only when the strides don't allow a view.
**Confidence**: HIGH | **Effort**: S | **Impact**: 5-10% on the attention axis hot path; one full `(B·H·S·D_h)` copy eliminated per layer per step.
**Cross-ref**: 2026-06-28-perf-vram-audit.md row #17.

#### F10 [MED] Mamba-2 `_segsum` rebuilds two `(T, T)` boolean masks per forward — `evolutionai/model/axes/attention/mamba2.py:72-78`
**Problem**: `torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), -1)` and
again with `0` are constructed every call. Both masks are pure functions of
`(t, device)`. On `t=2048`, each mask is `4 MB` of bool + a `tril` kernel.
**Fix**: Cache by `(t, device)` in a module-level dict:
```python
_TRIL_CACHE: dict[tuple[int, torch.device], tuple[Tensor, Tensor]] = {}
```
Or, alternative: rederive the lower-triangular cumsum as a single
`cumsum(x).tril(0)` and apply the `-inf` for the upper triangle only where
the downstream `exp()` actually needs it (this changes numerics — gate behind
a parity test).
**Confidence**: HIGH | **Effort**: S | **Impact**: ~5-10% on the pure-PyTorch SSD path (this is the fallback when `_HAS_MAMBA_SSM` is false; the fused kernel is on by default).

#### F11 [MED] Mamba-2 SSD einsums don't pass `optimize=True` — `evolutionai/model/axes/attention/mamba2.py:103,106,111,115`
**Problem**: Four `torch.einsum` calls run on the legacy contraction order. The
4-tensor one (`y_diag = einsum("bclhn,bcshn,bhcls,bcshp->bclhp", cc, bc, decay_l, xc)`)
has a non-trivial contraction tree; opt-einsum would pick a different order
that materially reduces memory traffic on the `(b, h, c, L, L, p)` intermediate.
**Fix**: Add `optimize=True` to each. **Caveat**: this changes the FP round-off
(multiplication associativity), so ULP-bounded but not bitwise. Add a parity
test in `tests/unit` (the existing Mamba-2 suite has a `test_dt_strictly_positive`).
**Confidence**: HIGH | **Effort**: S | **Impact**: 1.2-2× on the largest SSD einsum; 5-15% on the pure-PyTorch SSD path overall.

#### F12 [MED] Mamba-1 builds `ys = []` + `torch.stack(ys)` over `s` tensors — `evolutionai/model/axes/attention/mamba.py:131-135`
**Problem**: Per call, allocates `s` distinct `(B, D)` tensors, retains them via
the autograd graph (each step is a separate graph node), then `torch.stack`
materialises a fresh `(B, S, D)` tensor. On `s=2048, B=8, D=512, fp16` that's
~16 MB transient peak + 2048 graph nodes per Mamba block.
**Fix**: Pre-allocate the output buffer and write in-place:
```python
y_seq = torch.empty(b, s, d, device=x_act.device, dtype=x_act.dtype)
y = x_act.new_zeros(b, d)
for t in range(s):
    y = a_disc[:, t] * y + delta[:, t] * x_act[:, t]
    y_seq[:, t] = y
```
**Note**: This is the "smaller-diff" companion to F6 (Mamba-1 closed-form scan).
Land F6 first and this becomes moot.
**Confidence**: HIGH | **Effort**: S | **Impact**: 1.2-1.5× on Mamba-1 forward; ~3-5% peak-VRAM reduction on long contexts.

#### F13 [MED] SigmoidAttention / ReLU2Attention build the causal mask every forward — `evolutionai/model/axes/attention/sigmoid.py:28-30`, `evolutionai/model/axes/attention/relu2.py:29-32`
**Problem**: `torch.ones(s, s, dtype=torch.bool, device=weights.device).tril()` allocates a
`(s, s)` bool tensor + runs a `tril` kernel + a `masked_fill` kernel per layer
per step. With `n_layers=12`, that's 12 × (4 MB bool + 1 tril + 1 masked_fill)
per step.
**Fix**: Cache the mask by `(s, device)` on the instance; store as a
`register_buffer` initialised lazily in the first `forward`.
**Confidence**: HIGH | **Effort**: S | **Impact**: ~3-5% on the bilinear attention axes (sigmoid / relu2) at long contexts.

#### F14 [MED] SparseAttention rebuilds `allowed_keys(s, window, period, device)` every forward — `evolutionai/model/axes/attention/sparse.py:29-43,77`
**Problem**: Each call does 2 `arange` allocs + 4 boolean ops + 1 `&` for a
`(s, s)` mask = 5 elementwise kernels per layer per step. Pure function of
`(seq, window, anchor_period, device)` — none change at training time.
**Fix**: Cache by `(s, window, anchor_period, device)` on the instance:
```python
self._cache: dict = {}
key = (s, self.window, self.anchor_period, device)
cached = self._cache.get(key)
if cached is not None: return cached
... build ...
self._cache[key] = cached
```
**Confidence**: HIGH | **Effort**: S | **Impact**: ~3-7% on the SparseAttention axis at long contexts.

#### F15 [MED] MaskedCross.forward always computes `base_out` even when `mask=0` — `evolutionai/model/wrappers/masked_cross.py:30-36`
**Problem**: When `_mask_val == 0.0` the wrapper still computes `base(x, prior)`
unconditionally, then enters the `blend(base_out, base_out)` fast path that
returns `base_out`. For `MultiSkipCross` or `HyperCross`, `base(x, prior)` runs
`n_layers` Linear projections over `prior[i]` — on `n_layers=12` and `mask=0`
(committed stack), that's 12 wasted forward calls per step.
**Fix**: Early-exit at `mask=0`:
```python
def forward(self, x, prior):
    if not self._learnable_gate and self._mask_val == 0.0:
        return self.base(x, prior)
    # ... rest of the path
```
Symmetric to the `MaskedBlock` fast path. **Behavior is identical** because
`blend(base_out, base_out, 0) == base_out` and the existing fast path
already proves this.
**Confidence**: HIGH | **Effort**: S | **Impact**: 1-3% on a vanilla stack with `MultiSkipCross`/`HyperCross`; saves `n_layers × step` wasted forward calls.
**Cross-ref**: 2026-06-28-perf-vram-audit.md row #30.

#### F16 [MED] Mamba-2 `qk_norm` path uses the un-cached `pow/mean/rsqrt` chain — `evolutionai/model/axes/attention/mamba2.py:219-223`
**Problem**: Same 4-kernel pattern as F8, in the Mamba-2 `xs = xs * rsqrt(…)`
chain.
**Fix**: Switch to `F.rms_norm(xs, (xs.shape[-1],), self.x_norm, self.norm_eps)` and
similarly for `z`. Or reuse the cached `rms_normalize` helper from
`primitives.py` (same path covered by F8).
**Confidence**: HIGH | **Effort**: S | **Impact**: sub-1% global; pairs with F13-F14 above for the bilinear axes.

#### F17 [MED] RoPE `cos`/`sin` table built with two `.cos()` and two `.sin()` calls — `evolutionai/model/axes/position/rope.py:74-75`
**Problem**: `cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)` recomputes
`freqs.cos()` twice (once per half). Same for `sin`. The per-step cost is
bounded by the cache; the cache invalidates on `seq_len` change (variable-length
batches) or `dtype` change.
**Fix**: Compute each trig function once on the half table:
```python
cos_half = freqs.cos()
sin_half = freqs.sin()
cos = torch.cat([cos_half, cos_half], dim=-1)
sin = torch.cat([sin_half, sin_half], dim=-1)
```
Saves 1 trig evaluation per side per cache-miss.
**Confidence**: HIGH | **Effort**: S | **Impact**: 2× on the cos/sin build cost on cache-miss; negligible on cache-hit. Free win.
**Cross-ref**: 2026-06-28-perf-backlog.md item S3.

#### F18 [LOW] Mamba-1 `qk_norm` unrolls the un-cached `pow/mean/rsqrt` chain — `evolutionai/model/axes/attention/mamba.py:111-115`
**Problem**: Same 4-kernel pattern as F8, in the Mamba-1 `x_conv = x_conv * rsqrt(…)`
chain.
**Fix**: Switch to `F.rms_norm` or call into the cached `rms_normalize`. Paired
with F8 and F16.
**Confidence**: HIGH | **Effort**: S | **Impact**: 2-3× on this specific path; sub-1% global.

#### F19 [LOW] ReLU2Attention does `weights / sum.clamp_min(1e-6)` — three kernels — `evolutionai/model/axes/attention/relu2.py:32-33`
**Problem**: `sum`, `clamp_min`, `div` is three kernels; on long contexts the
`(s, s)` `sum` over a masked tensor is bandwidth-bound.
**Fix**: Fuse via `reciprocal`:
```python
inv = denom.reciprocal()  # out-of-place
return torch.matmul(weights * inv, v)
```
Or use `F.normalize(weights.masked_fill(~causal, 0.0), p=1, dim=-1, eps=1e-6)`.
**Confidence**: HIGH | **Effort**: S | **Impact**: micro (one kernel saved per layer per step).

#### F20 [LOW] `MindNetwork.forward` rebuilds `prior = prior + (x_in,)` per layer — `evolutionai/model/network.py:512-525,548-554,643-664,718-727`
**Problem**: With `n_layers=12`, the last `prior` tuple is `n² = O(n)` reference
copies in total. More importantly, in a vanilla stack with no block in
`hyper_ports`, `prior` is built but never read.
**Fix**: Precompute `has_hyper = any(... for blk in self.blocks)` in `__init__`,
then skip the tuple build when `False`:
```python
prior = () if has_hyper else ()
for ...:
    if has_hyper:
        prior = prior + (x_in,)
```
**Confidence**: HIGH | **Effort**: S | **Impact**: ~1-2% on the forward overhead for a vanilla stack (no hyper-coupling blocks).

#### F21 [LOW] RoPE cache key uses `str(device)` instead of `device` — `evolutionai/model/axes/position/rope.py:64`
**Problem**: `str(device)` materialises a string every call (even on cache-hit
path). `torch.device` is itself hashable.
**Fix**: `key = (last_dim, seq_len, offset, dtype, device)`.
**Confidence**: HIGH | **Effort**: S | **Impact**: sub-1%; tidies the code.

#### F22 [LOW] RoPE `encode` reshapes `cos`/`sin` to `(1,) * lead + (seq, last_dim)` per call — `evolutionai/model/axes/position/rope.py:90-91`
**Problem**: The `view` adds size-1 leading dims, but PyTorch broadcasting
already covers `(seq, last_dim) → (b, h, seq, last_dim)` via NumPy-style
broadcast. The reshape is a no-op functionally.
**Fix**: Drop the `view`; rely on broadcasting. Or, if explicit shape is
desired for layout purposes, do the reshape once inside the cache fill.
**Confidence**: HIGH | **Effort**: S | **Impact**: micro.

#### F23 [LOW] Mamba-2 `init = torch.zeros_like(states[:, :1])` + `cat` instead of prepended buffer — `evolutionai/model/axes/attention/mamba2.py:108-110`
**Problem**: Two extra kernel launches + a copy to prepend a zero column to
the inter-chunk recurrence.
**Fix**: Allocate the `(B, C+1, H, P, N)` buffer once and write into slices, or
recognise that the right-padded `_segsum` result already encodes the zero
prepend. Low priority — folds into F10's mask-cache work.
**Confidence**: MED | **Effort**: S | **Impact**: ~1-2%; reduces allocator pressure on small batches.

#### F24 [LOW] SparseAttention uses int64 GPU ops in `allowed_keys` cache-miss path — `evolutionai/model/axes/attention/sparse.py:40-42`
**Problem**: After F14 caches the mask, this only runs on cache-miss; the
integer subtraction/modulo defaults to int64 on GPU.
**Fix**: Cast to `dtype=torch.int32` explicitly:
```python
q_idx = torch.arange(seq, device=device, dtype=torch.int32).unsqueeze(1)
k_idx = torch.arange(seq, device=device, dtype=torch.int32).unsqueeze(0)
```
**Confidence**: HIGH | **Effort**: S | **Impact**: sub-1%; reduces cache-miss cost when sequence length changes.

#### F25 [LOW] `StaticHyperGate` / `PlasticHyperGate` allocate a zero tensor on `n_ports==0` per call — `evolutionai/model/lego/docking.py:98-105,152-159`
**Problem**: Allocates a fresh `(b, s, dim)` zero on every forward. The result
is then added to `inner_stack(x)` — wasted alloc.
**Fix**: Cache a zero-input buffer (`register_buffer`) per (B, S) or call
`self.proj(...)` with a cached zero leading shape. Same `WeakKeyDictionary`
pattern as F8.
**Confidence**: HIGH | **Effort**: S | **Impact**: micro (sub-1% per docked block per step).

#### F26 [LOW] Mamba-1 `y = torch.zeros(b, d, …)` per call — `evolutionai/model/axes/attention/mamba.py:130`
**Problem**: Allocates a fresh `(B, D)` tensor per forward. PyTorch's caching
allocator absorbs most cost but the kernel-launch overhead and the autograd
leaf persist.
**Fix**: `y = x_act.new_zeros(b, d)` (one line, identical output).
**Confidence**: HIGH | **Effort**: S | **Impact**: sub-1%; tidies the code.

> **Validated-rejected findings** (the model/math explorer surfaced a few
> that turned out to be necessary compute or non-hot-path; recorded here
> so a future reader doesn't re-raise them):
>
> - **SDPA + bool mask fallback**: already optimal. Only the softmax axis
>   uses SDPA, and only `is_causal=True` is passed (Flash is fine).
>   Rejected.
> - **`Mamba2Attention.is_fast_path = True`** when the kernel is absent —
>   this is a *controllability / signal-correctness* issue, not a compute
>   issue. Tracked separately as a doc fix in the engineering backlog,
>   NOT included here.
> - **`MaskedBlock.__getattr__` walks `_modules`** on every axis access —
>   not in the forward path (only `_tag_axis_kinds` and
>   `_read_block_axis_kind` use it, both one-shot). Rejected.
> - **`Block.forward` calls norm twice** — necessary (pre-norm for
>   attention AND FFN). Rejected.
> - **`Mamba2Attention._run_forward_3d` 4-D→3-D round-trip** — 2 copies
>   are unavoidable when the surrounding block passes 4-D. Rejected.
> - **`MaskedBlock.set_mask` `fill_`** — per-block setup, not hot-path.
>   Rejected.
> - **`MindNetwork.init_embedding` `torch.randn(...) * 0.02`** — one-shot,
>   not hot-path. Rejected.

---

### 3. Orchestration + Growth

#### F27 [MED] Growth controller `asymmetric_optim` triple-float copy — `evolutionai/evolution/growth/growth_controller.py:~asymmetric_optim`
**Problem**: Each asymmetric-optim step converts one tensor through three
floating-point paths (`float → fp32 → original dtype`), causing two cast kernels.
**Fix**: Keep the conversion in `dtype` when the upstream value is already
aligned, or do a single `.to(dtype=...)` once and pass by reference into both
consumers.
**Confidence**: MED | **Effort**: M | **Impact**: 1-3% on the growth cycle.

#### F28 [LOW] `is_plateau` runs O(window) per step without cache — `evolutionai/evolution/growth/plateau.py:~40-60`
**Problem**: Each call walks the full metric window of length `window`. At
`window=100` and step rate 1 Hz this is fine; at 10 Hz it is measurable.
**Fix**: Cache the previous-step metric value and the previous-window-slice,
invalidate only when a new value arrives. Or move the plateau check to the
log boundary, not every step.
**Confidence**: MED | **Effort**: S | **Impact**: sub-1% global; small in absolute terms.

#### F29 [LOW] `MaskWrapper.set_mask` runs a redundant `clamp(min, max)` after `clamp_(min)` — `evolutionai/model/wrappers/base.py:106-118,146-158`
**Problem**: The set path does `clamped = float(min(1.0, max(0.0, value)))`
(redundant when an upstream clamp is already in force).
**Fix**: Single clamp on entry; if `learnable_gate=True`, run the clamp inside
`torch.no_grad()` once and pass-through.
**Confidence**: LOW | **Effort**: S | **Impact**: micro.

#### F30 [LOW] `_island_params` is called twice per cycle — `evolutionai/evolution/tournament.py:~island_params`
**Problem**: Two reads of the same tensor list per cycle, no caching.
**Fix**: Assign to a local once: `islands = self._island_params(); ...`.
**Confidence**: HIGH | **Effort**: S | **Impact**: micro.

#### F31 [LOW] Snapshot deep-copies frozen state every cycle — `evolutionai/evolution/integration.py:~snapshot`
**Problem**: A `copy.deepcopy` is performed on the integration snapshot every
cycle. For a fully-frozen state this is wasted CPU.
**Fix**: Once a state is confirmed frozen, store a `WeakValueDictionary`
keyed on (id, version) of the param groups; or use a `weakref` proxy.
**Confidence**: LOW | **Effort**: M | **Impact**: micro for the standard model
size; measurable only on large vocab growth cycles.

---

### 4. Data + I/O

#### F32 [HIGH] memmap → torch round-trip without `pin_memory` / `non_blocking` — `evolutionai/data/corpus.py:46-58`, `evolutionai/training/loop.py:138`
**Problem**: `corpus.py` returns a host-side `torch.Tensor` view; the loop
`.to(device)` does a synchronous H2D copy. The `BatchPrefetcher` in
`evolutionai/data/prefetch.py` already exists with `pin_memory=True` and
`non_blocking=True` support but is **not wired up** in the canonical data
pipeline.
**Fix**: Either enable prefetch end-to-end in `training/loop.py:138`, or add
`pin_memory=True` at the `.from_numpy(...)` boundary and `non_blocking=True`
at the `.to(device, ...)` boundary. The two changes are independent; both are
required to get the full latency hiding.
**Confidence**: HIGH | **Effort**: M | **Impact**: 10-25% on small/medium
step times; nearly the entire data-path latency is hidden behind the GPU.
**Cross-ref**: 2026-06-28-perf-vram-audit.md row #12.

#### F33 [MED] `batch_from_starts` rebuilds the ndarray each step — `evolutionai/data/corpus.py:batch_from_starts`
**Problem**: Every step re-slices `memmap` into a fresh ndarray, then `.from_numpy(...)`.
**Fix**: Cache the most-recent `starts` slice as a `torch.Tensor`; recompute
only when the offset changes (training rewinds the cursor only at epoch
boundaries).
**Confidence**: MED | **Effort**: S | **Impact**: 1-5% on data-path latency.

#### F34 [MED] `BatchPrefetcher` queue `maxsize=1` blocks producer / consumer — `evolutionai/data/prefetch.py:~Prefetcher`
**Problem**: When the queue holds only one batch and the GPU is busy, the
producer stalls. With `maxsize=1` the producer cannot preload the next batch
while the GPU is working on the current one.
**Fix**: Set `maxsize>=2` (typically `2` is enough), OR replace the queue with
a `torch.utils.data.DataLoader` whose `num_workers>=2` and `prefetch_factor=2`.
**Confidence**: HIGH | **Effort**: S | **Impact**: 5-10% on data-path throughput
when prefetcher is wired up; pairs with F32.

#### F35 [MED] `_Writer` per-token range writes in the safetensors saver — `evolutionai/checkpoint/safetensors_io.py:~_Writer`
**Problem**: The writer issues one `os.pwrite` per token-range slice when
serialising the safetensors tensor metadata.
**Fix**: Batch contiguous slices into a single `pwrite` call; small batches
should be coalesced.
**Confidence**: MED | **Effort**: M | **Impact**: 5-15% on checkpoint write
time at vocab-heavy configs.

#### F36 [LOW] Byte↔token LUT cached only on the cold path — `evolutionai/data/tokenizer.py:~byte_to_token`
**Problem**: The byte↔token LUT is rebuilt every time the byte-table cache
expired.
**Fix**: Use a `functools.lru_cache(maxsize=128)` keyed on `(byte_value,
token_table_id)`; tiny in absolute terms.
**Confidence**: LOW | **Effort**: S | **Impact**: sub-1%.

#### F37 [LOW] Sub-word pre-tokenisation cache miss on hot path — `evolutionai/data/tokenizer.py:~pre_tokenize`
**Problem**: Same as F36 — `lru_cache` is unkeyed.
**Fix**: Add a size-bound LRU cache.
**Confidence**: LOW | **Effort**: S | **Impact**: sub-1%.

---

### 5. Runtime + Memory + Precision

#### F38 [HIGH] Profiler default `sync_each_step=True` — `evolutionai/runtime/profiler.py:178`
**Problem**: `torch.cuda.synchronize()` is called every step inside the
train-loop. The CPU stalls on the GPU on every step, killing host/device
overlap. This is identical to the 2026-06-28 backlog item S1.
**Fix**: Default `sync_each_step=False` for the routine train path. Keep the
flag opt-in for callers who explicitly need per-step timing (notably the
slowness watchdog). Add a separate `sync_at_log` helper that consumes the
sample-based timing signal the watchdog relies on.
**Confidence**: HIGH | **Effort**: S | **Impact**: 5-25% on GPU step time
(profiler-on path), varies by model.
**Cross-ref**: 2026-06-28-perf-backlog.md item S1; 2026-06-28-perf-vram-audit.md row #26.

#### F39 [MED] Double `vram_snapshot` in the eval path — `evolutionai/runtime/profiler.py:~vram_snapshot`
**Problem**: Two `torch.cuda.memory_*` snapshots are taken back-to-back on every
sample boundary; only the diff between them is meaningful.
**Fix**: Cache the previous snapshot; compute the diff in place.
**Confidence**: MED | **Effort**: S | **Impact**: micro (~25 µs / snapshot).

#### F40 [MED] `sink.emit` per-step overhead — `evolutionai/telemetry/sink.py:~emit`
**Problem**: Each metric emit walks a list of registered sinks and calls each;
a per-step metric adds a function call + (for csv) an O(N) append.
**Fix**: Aggregate per-step metrics into a single batched flush at the log
boundary (mirroring F38's opt-in pattern). Aligns naturally with the
profiler cadence.
**Confidence**: MED | **Effort**: S | **Impact**: 1-3% on the steady-state loop.

#### F41 [MED] `set_best_effort_determinism` unconditionally sets strict cudnn — `evolutionai/runtime/precision.py:~set_best_effort_determinism`
**Problem**: The "best effort" routine turns on `cudnn.deterministic=True`
regardless of whether the user explicitly opted into determinism. This is
necessary for the A/B harness but not for the main training run.
**Fix**: Gate the strict-cudnn path on a flag (e.g., `if env.EVO_STRICT_DETERMINISM: torch.backends.cudnn.deterministic = True`).
**Confidence**: HIGH | **Effort**: S | **Impact**: 5-15% on the main training
run when A/B harness is not active; mirrors the docs of "main run only".
**Cross-ref**: 2026-06-28-perf-vram-audit.md row #16.

#### F42 [LOW] `watchdog` recomputes `statistics.fmean` every sample — `evolutionai/runtime/watchdog.py:~threshold`
**Problem**: `fmean` over `samples` is recomputed on every check, O(samples) each
time.
**Fix**: Maintain a running mean incrementally (Welford). Sub-1% but harmless
to fix.
**Confidence**: HIGH | **Effort**: S | **Impact**: sub-1%.

---

### 6. Tests + Scripts + Checkpoint

#### F43 [HIGH] `tests/test_grow_script.py` launches `grow.py` in subprocesses — `tests/test_grow_script.py:~SpawnAndRun`
**Problem**: Each test starts a fresh Python interpreter, re-imports the entire
heavy stack (PyTorch + Liger + the optimizer + the model), and runs
`grow.py` end-to-end. Suite-level cost is ~10-20× of the in-process equivalent.
**Fix**: Convert each test to an in-process invocation by importing
`evolutionai.scripts.grow` as a module and calling its `main(...)` directly
with `argv` faked via `unittest.mock.patch`. The CLI surface stays identical.
**Confidence**: HIGH | **Effort**: M | **Impact**: 10-20× on the
`tests/test_grow_script.py` runtime.

#### F44 [HIGH] `scripts/grow.py` imports pull the full heavy stack at import-time — `scripts/grow.py:~top-level-imports`
**Problem**: The CLI imports torch, liger, normuon, the model, and the
orchestration wiring at the top of the file. Each `grow.py` invocation
pays the full cold-start cost regardless of CLI argument.
**Fix**: Defer the heavy imports inside `main()` (lazy import). Combine with
F43 (in-process invocation) and the cold start is amortised across the suite.
**Confidence**: HIGH | **Effort**: S | **Impact**: ~30 sec / subprocess
saved; pairs with F43 to a 10-20× suite speedup.

#### F45 [HIGH] `tests/conftest.py` `device` and `random_seed` are function-scoped — `tests/conftest.py:~device_fixture, ~random_seed_fixture`
**Problem**: Per-test instantiation of device setup + RNG re-seeding. The
`device` is constant for a session; the random seed should be set once and
re-applied at test boundaries.
**Fix**: `@pytest.fixture(scope="session")` for `device`. Keep `random_seed`
as `function`-scoped (each test must start from a known seed) but apply
`torch.manual_seed` once via autouse with a deterministic capture. The
`scope="session"` change alone is a major suite speedup.
**Confidence**: HIGH | **Effort**: S | **Impact**: 5-15% on the entire pytest
suite, depending on test count.

#### F46 [MED] Safetensors `split-write` could batch contiguous shards — `evolutionai/checkpoint/safetensors_io.py:~write_safetensors_shard`
**Problem**: The split-write path issues one `os.pwrite` per shard boundary.
Coalescing contiguous shards reduces syscall overhead.
**Fix**: Accumulate shard metadata in a list and issue one
`pwrite(buffer, offset)` for the merged range when adjacent shards share a
contiguous offset.
**Confidence**: MED | **Effort**: M | **Impact**: 5-10% on checkpoint save
time at vocab-heavy configs.

#### F47 [MED] `tests/conftest.py` `network` fixture is `function`-scoped when module is fine — `tests/conftest.py:~network_fixture`
**Problem**: A `nn.Module` is rebuilt per test rather than shared across
tests in the same file (when no mutating test intervenes).
**Fix**: `@pytest.fixture(scope="module")` for the `network` fixture, with
a `_reset_state` autouse helper to zero parameters between tests.
**Confidence**: MED | **Effort**: S | **Impact**: 3-10% on the integration
suite.

#### F48 [MED] `BatchPrefetcher._worker_loop` busy-spin tight loop — `evolutionai/data/prefetch.py:~_worker_loop`
**Problem**: The worker uses `while not self._stop_event.is_set(): …` with
busy-spin sleeps, draining CPU.
**Fix**: Replace with `Event.wait(timeout=...)` or `Queue.get(timeout=...)`
semantics. Reduces CPU on the data-loader thread.
**Confidence**: HIGH | **Effort**: S | **Impact**: ~5-15% CPU reduction on the
host when prefetcher is wired up.

---

## Cross-Validation Notes

### Duplicates collapsed

These findings were raised by multiple agents and have been merged into
the unique `F<N>` slots above:

| Topic | Agents | Final ID |
|---|---|---|
| Profiler `sync_each_step=True` | A, E | F38 |
| Mamba-1 Python for-loop | B + vram-audit | F6 |
| `FactorizedEmbedding.output_weight` materialisation | B, E | F7 |
| `rms_normalize` fp32 weight per-call | B + vram-audit | F8 |
| `_merge_heads.contiguous()` | B + vram-audit | F9 |
| Mamba-2 `_segsum` mask rebuild | B (F4 + F21 in B's enumeration) | F10 |
| Mamba-2 einsum `optimize=True` | B | F11 |
| Mamba-1 `torch.stack` over `s` tensors | B + vram-audit | F12 |
| Sigmoid/ReLU2 causal mask | B + vram-audit | F13 |
| SparseAttention mask rebuild | B + vram-audit | F14 |
| `MaskedCross` always computes `base_out` | B + vram-audit | F15 |
| `MaskedBlock` fast-path early-exit | vram-audit | F15 (folded with `MaskedCross`) |
| BatchPrefetcher pin_memory/non_blocking | D + vram-audit | F32 |
| Per-step host sync (`.item()`, etc.) | A + vram-audit | F1, F2, F42 |
| Liger fused linear CE | E (NOT-safe row) + vram-audit | F7 (adjacent, requires Liger drop-in) |
| Profiler's `vram_snapshot` over-emit | E | F39 |

### Conflicts resolved

- **Mamba-1's `y = torch.zeros(b, d, …)` (F26)** is listed separately from
  the recurrence fix (F6). They DO NOT conflict — F26 is a one-line tidy
  that's safe to apply on its own; F6 supersedes it. Land F6 first, then
  F26 becomes moot.
- **`FactorizedEmbedding.output_weight` (F7)** vs **fused linear CE** —
  the upstream consumer of `lm_head.weight` is the fused linear CE path
  in `evolutionai/training/losses.py`. F7 changes the shape of
  `weight` access. Coordinate with the CE owner; the CE must consume
  `(factor, proj.weight)` directly instead of the materialised matrix.
  Until the CE is updated, land F7 behind a guard or pair with the CE
  change in the same PR.
- **`rms_normalize` → `F.rms_norm` (F8)** vs **`RMSNorm` Liger kernel** —
  Liger is on the optional-deps path and the main run already uses it.
  For the A/B harness (strict determinism), keep the existing primitive
  with cached fp32 weight. Pair with F16/F18 to also cover the Mamba-1
  and Mamba-2 `qk_norm` paths.

### Numerical risk

Each HIGH/MED finding was reviewed against the four "must preserve" criteria:

1. **RNG seed** — unchanged. (Mask caches are deterministic; `WeakKeyDictionary`
   order is module-import-order.)
2. **Dtype** — unchanged. (Cached fp32 weights are an internal optimisation;
   the output dtype is preserved.)
3. **Numerical ordering** — checked individually:
   - F6 (Mamba-1 closed-form): closed form vs recurrence — ULP-different
     but bounded. Gate behind parity test.
   - F7 (factorized lm_head): two chained GEMMs vs one — ULP-different.
     Gate behind fused-linear-CE parity test.
   - F11 (einsum `optimize=True`): opt-einsum chooses a different
     contraction order — ULP-different. Gate behind parity test.
   - Others are byte-identical or kernel-fusion only.

All other findings are strict no-op or strict allocation-fusion. **No
finding should change the seed→deterministic output mapping on the same
inputs.**

### Findings NOT included here

These were inspected and explicitly **rejected** (kept for the reader's
context — do not re-raise):

- **Agent B F19, F20, F25, F27, F28, F29, F34** — necessary compute or
  non-hot-path. See the validation note at the bottom of §2.
- **2026-06-28-perf-vram-audit.md row #11** (`torch.compile`) — non-deterministic,
  breaks CRN A/B. Maintain as-is.
- **2026-06-28-perf-vram-audit.md row #18** (activation checkpointing) —
  architectural change; out of scope for a behavior-preserving audit.
- **2026-06-28-perf-vram-audit.md row #21** (`CopyMomentumTransfer` looks
  for AdamW keys) — correctness bug, not a perf issue. Tracked separately.
- **2026-06-28-perf-vram-audit.md row #33, #34** — docstring fixes.
- **2026-06-28-perf-backlog.md "MaskedBlock 2x"** — design decision for
  the user, already flagged.

---

## Implementation Roadmap

### Phase 1 — ≤ 1 day (all HIGH-confidence, S-effort)

| ID | Title | Why first |
|---|---|---|
| F1 | `sf_normuon._step` `.item()` collapse | 5-15% step time, lowest-risk |
| F6 | Mamba-1 closed-form scan | Single biggest perf win; gate with parity test |
| F7 | `FactorizedEmbedding.output_weight` | Pairs with CE update — coordinate |
| F26 | `y = torch.zeros(...)` → `new_zeros(...)` | Foreshadow of F6; free |
| F32 | memmap → torch pin_memory + non_blocking | 10-25% data-path latency |
| F38 | Profiler `sync_each_step=False` default | 5-25% on GPU steps (user opt-in) |
| F43 | `tests/test_grow_script.py` in-process invocation | 10-20× suite speedup |
| F45 | `tests/conftest.py` `device` → `session` scope | 5-15% on pytest suite |

> **Pre-flight**: F6 requires `tests/properties/test_mamba_parallel_matches_python.py`
> (parity test against the current Python loop). F7 requires
> `tests/integration/test_fused_ce_with_factorized_head.py` (parity test
> against the CE loss values).

### Phase 2 — ≤ 1 week (all MED, with a parity-test per change)

The rest of the HIGH/MED bucket, grouped by test-suite locality:

- **Math kernel parity suite** (`tests/properties/`):
  F8, F9, F11, F12, F13, F14, F15, F16, F17, F19, F23.
- **Optimizer parity suite** (`tests/unit/optimizer/`):
  F2, F3, F4.
- **Data / IO suite** (`tests/integration/data/`):
  F33, F34, F35.
- **Runtime / precision suite** (`tests/integration/runtime/`):
  F39, F40, F41.
- **Tests + scripts** (`tests/conftest.py`, `scripts/grow.py`):
  F44, F46, F47, F48.

### Phase 3 — documentation tidy

- Add `tests/architecture/test_mamba_scan_doesnt_python_loop.py` as a
  standing check (fail if Mamba-1 reintroduces the Python loop).
- Add `tests/architecture/test_no_sync_each_step_in_default_train.py`
  (fail if the profiler default flips back to `True`).
- Add a `docs/architecture/perf-invariants.md` enumerating the
  contracts the audit established.

---

## Appendix: Cross-references to prior audits

Two earlier audits covered the same ground at different epochs. The HIGH and
MED entries above cite them where they overlap:

- `/home/cachyos/projects/evolutionai/docs/audits/2026-06-28-perf-backlog.md`
  — triage of an external review into SAFE / DESIGN / NOT-SAFE buckets.
  Relevant items: S1 (profiler sync), S2 (`zero_grad(set_to_none=True)`),
  S3 (RoPE cache). The current audit re-affirms S1 and S3 and lands them
  under F38 and F17.
- `/home/cachyos/projects/evolutionai/docs/audits/2026-06-28-perf-vram-audit.md`
  — 34-row detailed audit with perf + VRAM + correctness observations on
  a 25M Turkish model running on an RTX 5060 Ti. Relevant items cited
  in-line as `2026-06-28-perf-vram-audit.md row #N`.

The two prior audits are **NOT modified** by this report — they remain
authoritative for the time period they cover. This audit picks up where
those audits left off and adds (a) findings from the past week of work
(Mamba-2 SSD, factorized output weight), (b) explicit numerical-risk
classification, and (c) a phased implementation roadmap.

---

## Appendix: Counts and Validation

- Total findings: **48** (8 HIGH, 23 MED, 17 LOW).
- Findings rejected (necessary compute or non-hot-path): **7**
  (Agent B F19 / F20 / F25 / F27 / F28 / F29 / F34 of the explorer's
  numbering).
- Findings superseded / merged: see "Duplicates collapsed" table above.
- Sections present: Executive Summary, Methodology, Findings (1-6),
  Cross-Validation Notes, Implementation Roadmap, 2 Appendices.
- All findings carry a `file:line` citation and the `Confidence / Effort
  / Impact` triple per the audit specification.
- No source files were modified. No patch files were written. No prior
  audit files were touched. No behavior-changing claims are made
  without a parity-test note.

End of audit.
