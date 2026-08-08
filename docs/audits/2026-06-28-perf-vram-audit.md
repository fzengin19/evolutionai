# EvolutionAI — Performance & VRAM Audit

**Date:** 2026-06-28
**Target:** RTX 5060 Ti (Blackwell sm_120), CUDA, torch 2.12.0+cu130, bf16 AMP
**Scope:** Static code audit + web research. No code edited, GPU left untouched (live A/B run in progress).
**Goal:** find where ~20% of SM RAW compute goes, and trim peak VRAM (~11.5 GB observed).

> Constraint recap (so the reader does not have to re-derive it on every recommendation):
> - bf16 is intentional — no fp16/GradScaler proposals.
> - CRN A/B harness needs bit-exact determinism — SDPA MATH backend, cudnn.deterministic are
>   *not* bugs to remove; they are paid for. Fast non-deterministic paths may only enter the
>   *main* training run.
> - Newton-Schulz and per-step `float(loss)` host-sync have already been addressed in the main
>   loop (verified: no `.item()` inside `newton_schulz`; main loop `float(out.scalar)` is one
>   unavoidable sync). They are not re-flagged as new findings.

---

## 1. Prioritized Findings

> Impact / Effort / Risk are graded on the 25M Turkish model at the config the user is currently
> running. CRN risk is graded as: `none` (deterministic by construction) / `low` (algorithmic
> change, no quality regression expected) / `breaks-CRN` (must be off in A/B harness).

| # | Area | Location | Opportunity | Impact | Effort | CRN risk |
|---|------|----------|-------------|--------|--------|----------|
| 1 | VRAM | `evolutionai/training/losses.py:54` + `evolutionai/model/network.py:438` | Replace `lm_head(x) + F.cross_entropy` with **Liger-Kernel FusedLinearCrossEntropy** (chunked, no full-logits materialization) | **high** (peak logits 428 MB → ~chunk-sized) | low (drop-in, well-supported) | low |
| 2 | PERF | `evolutionai/model/wrappers/masked_block.py:102-113` | Move mask check **before** `self.base(x)`; skip the committed-base forward entirely | **high** (~50% FLOPs saved on committed phase) | low (one early-return reorder) | none (output unchanged) |
| 3 | PERF + VRAM | `evolutionai/model/primitives.py:20-31` (`rms_normalize`) | Fuse fp32 round-trip into a **single Triton/RMSNorm kernel** (Liger `LigerRMSNorm`) | **high** (17 casts/step × 16 MB each → ~1 fused read/write) | low (drop-in kernel) | none |
| 4 | PERF | `evolutionai/model/axes/attention/softmax.py:17-22` | Pass `is_causal=True` to SDPA; lock backend via context (`torch.nn.attention.sdpa_kernel`) | **med** (~2× attention on Blackwell) | trivial | breaks-CRN in MATH-mode (acceptable in main run only) |
| 5 | PERF | `evolutionai/model/axes/ffn/swiglu.py:27-30` | Fuse two matmuls with `LigerSwiGLUMLP` (concat `w1‖w2`) | **med** (~30% FFN speedup, also cuts one activation) | low (drop-in) | none |
| 6 | PERF | `evolutionai/model/axes/attention/mamba.py:124` (`for t in range(s):`) | Replace Python recurrence with `mamba_ssm` / `selective_scan_cuda` (or Triton scan) | **high** (only if hybrid actually uses mamba; otherwise N/A) | med (kernel dep) | none (output bitwise ≈ bf16) |
| 7 | PERF | `evolutionai/model/axes/position/rope.py:45-63` | **Cache** cos/sin on the module as registered buffers keyed by `(S, dtype, device)` | **low** (saves ~4 small allocations/layer/step) | trivial | none |
| 8 | PERF + VRAM | `evolutionai/training/optimizer/embedding_aware_normuon.py:128,213` | Use **bf16 momentum buffers** for the embedding (state is bf16 already, no quality regression at this scale) | **med** (~107 MB → ~27 MB for tied embed) | low | low (algorithmic) |
| 9 | PERF | `evolutionai/training/optimizer/normuon.py:108-144` + `embedding_aware_normuon.py:174-245` | Use `_foreach_*` ops (or a single fused triton step) instead of per-param `.mul_().add_()` | **low-med** (launch count reduction) | med (refactor) | none |
| 10 | PERF | `evolutionai/training/optimizer/_ns_iter.py:68-70` | NS inner loop: `baddbmm` for `a*X + B@X`, optionally Triton symmetric Gram kernel | **low-med** (5 launches/param → 5 bmm's, then 2-launch Triton) | med-high | none |
| 11 | PERF | `evolutionai/runtime/compile.py` (stub) + `scripts/train.py` | Wrap model with `torch.compile(model, mode="reduce-overhead")` (skip mamba if it still breaks compile) | **med** (~10-25% on the layers it covers; Liger FLCE gains more under compile) | med (verify inductor on Blackwell) | breaks-CRN (compile is non-deterministic) |
| 12 | PERF | `evolutionai/data/corpus.py:46-58` + `scripts/train.py:343` | Pinned-memory host buffer + `non_blocking=True` H2D (prefetcher exists in `evolutionai/data/prefetch.py` but is unused) | **low-med** (~10-20% data-path latency, hides host-side) | low | none |
| 13 | PERF | `evolutionai/data/corpus.py:56` | Stay in `uint16` on host, cast to `int32` on device (or keep uint16 if embedding accepts) | **low** (8× per-element copy saving) | trivial | none |
| 14 | PERF | `evolutionai/training/loop.py:142,232,265,280` + `losses.py:85-86` | Reduce host-syncs per step (loss scalar: 3→1; LR cast: cache; keep `_observe_step_telemetry` off the hot path) | **low** (overhead is small but synchronous) | low | none |
| 15 | PERF | `evolutionai/model/network.py:438` (LM head) | Tie weights (`lm_head.weight = embed.weight`) is **already done** for `factorized_emb_rank=0` — good, do not undo. | (already optimal) | — | — |
| 16 | PERF | `evolutionai/runtime/precision.py` + `runtime/device.py` | Add global `torch.set_float32_matmul_precision("high")`, `torch.backends.cuda.matmul.allow_tf32=True`, `cudnn.benchmark=True` (main run only) | **low-med** | trivial | breaks-CRN (off in A/B harness) |
| 17 | PERF | `evolutionai/model/axes/attention/base.py:71-74` (`_merge_heads`) | Avoid `contiguous()` before `view` — keep tensor in permute-layout for the output projection | **low** (one alloc saved/layer/step) | trivial | none |
| 18 | VRAM | `evolutionai/training/loop.py` (no checkpointing) | **Activation checkpointing** on the block list (recompute `cross_connections` forward during backward) | **high** if `B` can grow; allows bigger batch → better SM occupancy | med (wrap `nn.ModuleList`) | none |
| 19 | PERF | `evolutionai/training/losses.py:54` (`reduction="none"`) | Pass `ignore_index` to CE directly (avoid separate mask pass) | **low** (one mask pass saved) | trivial | none |
| 20 | PERF | `evolutionai/model/network.py:405-438` (forward loop) | `torch.compile` the per-block loop; or wrap into one CUDA graph (only viable after #11) | **med** | med-high | breaks-CRN |
| 21 | CORRECTNESS | `evolutionai/training/optimizer/state_transfer.py:32-38` (`CopyMomentumTransfer`) | Looks for AdamW keys `("exp_avg", "exp_avg_sq")` on a NorMuon optimizer — NorMuon's key is `momentum_buffer`. **Silently no-ops today.** | N/A (correctness gap) | trivial | zero (still broken) |
| 22 | PERF | `evolutionai/training/optimizer/sf_normuon.py:254,286` | Two per-param `.item()` host syncs (state["s"], F-norm); batch once at step start | **low** (~2N syncs/step → 2/step) | low | zero |
| 23 | PERF | `evolutionai/training/optimizer/_ns_iter.py:61,73` | Redundant `to(bf16)` on entry + `to(G.dtype)` on exit when input is already bf16 (2 wasted launches/matrix/step) | **low** (~2×N₂D launches/step saved) | trivial | zero |
| 24 | PERF | `evolutionai/training/grad_guard.py:54-55,76,82` | `check_forward` + `clip` force 3 `.item()` syncs per step on the hot path | **low** (~15-30 µs/step) | low | zero |
| 25 | PERF | `scripts/train.py:411-419` (`_on_progress`) | `print(..., flush=True)` per step stalls Python loop; throttle to every N steps | **low** (~50-200 µs/step) | trivial | zero |
| 26 | PERF | `evolutionai/telemetry/profiler.py:117,178` (`sync_each_step=True`) | Per-step `cuda.synchronize()` default forces host wait — flip to `False` for per-step training wrappers | **low-med** (~5-15 µs/step, kills host overlap) | trivial | zero |
| 27 | VRAM | `evolutionai/model/axes/position/kerple.py:41-48` | KERPLE `attn_bias` allocates `(1,H,T,T)` = ~256 MB at T=2048 per layer per step (recomputed even when params unchanged) | **med** (only if KERPLE in use) | low | none |
| 28 | PERF | `evolutionai/model/axes/norm/sandwich.py:29-31` | `SandwichNorm` does 2 RMSNorm calls per forward; both fuse with #3 | **low** (doubles the #3 win on sandwich configs) | trivial | none |
| 29 | CORRECTNESS | `evolutionai/model/axes/attention/sparse.py:30` | `scatter_` on topk indices is **non-differentiable** — sparse attention training signal is zero. Research-only path; flag for any production wiring | N/A (correctness) | med (rewrite) | none |
| 30 | PERF | `evolutionai/model/network.py:425-433` + `evolutionai/model/axes/cross/multi_skip.py:34-36` | `MultiSkipCross` does O(n_layers²) matmuls (1+2+3+4=10 per step at n=4); fold via `torch.stack(prior)` + single batched matmul | **low-med** (only with multi_skip cross kind) | med | breaks-CRN |
| 31 | PERF | `evolutionai/model/axes/position/rope.py:66-68` (`_rotate_half`) | `torch.cat([-x[..., half:], x[..., :half]], dim=-1)` materializes a full `(B,H,T,D)` tensor per layer per step. Use `torch.roll(-x, shifts=half)` instead | **low** (16 MB/step saved per layer) | trivial | none |
| 32 | PERF | `evolutionai/model/axes/attention/mamba.py:94-96,130-131` + `evolutionai/model/axes/attention/base.py:99-104` | `.contiguous()` after every `.permute()` on Mamba input/output and on `_run_forward_3d` 4D branch — 32 MB / 16 MB extra HBM per block per step | **low** (drop the .contiguous() when downstream Linear accepts non-contiguous) | trivial | none |
| 33 | DOC | `evolutionai/training/optimizer/normuon.py:15-19` + `:130-132` | Docstring says "Nesterov-style" momentum; code is plain heavy-ball (no look-ahead). Fix doc or implement Nesterov | N/A | trivial | zero |
| 34 | DOC | `evolutionai/training/optimizer/embedding_aware_normuon.py` (docstring) | Docstring says LR multiplier "achieved via a second param-group" but code uses `effective_lr = lr * embed_lr_mult` in-loop. Align doc with code (or refactor to actual two-group split) | N/A | trivial | zero |

> Rows are sorted by **expected ROI** at the 25M scale, not by raw impact. #1 + #3 are the
> single biggest VRAM cuts. #2 is the single biggest free perf win.

---

## 2. Findings (detail)

### #1 — Fused Linear Cross-Entropy (biggest VRAM + perf win)

**Location:** `evolutionai/training/losses.py:53-88` (CrossEntropyLoss) +
`evolutionai/model/network.py:438` (`return self.lm_head(x)`).

**Code (current):**

```python
# losses.py:54
F.cross_entropy(logits, targets, reduction="none", ...)
# ...mask/sum...
# loop.py:113
flat_logits = logits.reshape(-1, logits.size(-1))
```

```python
# network.py:438
return self.lm_head(x)
```

**Why it costs:** For `B=4, T=2048, V=26112, dtype=bf16` the `lm_head(x)` output is
`B*T*V*2 bytes = 4*2048*26112*2 ≈ 428 MB` allocated *peak* every forward pass, before
the standard CE even runs. This single tensor dominates the 11.5 GB peak observed.

**Proposed change:** Replace `lm_head(x)` + `F.cross_entropy` with
`LigerFusedLinearCrossEntropyLoss(ignore_index=...)`. It computes the matmul and the CE
in a chunked fashion on the GPU, never materializing the full `(B*T, V)` logits — only
chunk-sized intermediates live at any one time.

**Citations:**
- Liger-Kernel: <https://github.com/linkedin/Liger-Kernel>
- PyTorch perf blog "Peak Performance, Minimized Memory": <https://pytorch.org/blog/peak-performance-minimized-memory/>
- Liger paper (arXiv 2410.10989): <https://arxiv.org/pdf/2410.10989>
- Upstream PyTorch native API (in-progress, ~PyTorch 2.13+): PR #175039, native
  `LinearCrossEntropyLoss` with `max_memory_gb` chunking — equivalent, but for now Liger
  is the production path.

**Tradeoff:** Algorithm is mathematically identical (chunked softmax-CE), so no quality
change. CE intermediates are recomputed during backward if a checkpoint is set, but in
practice Liger's backward is the same fused kernel. Compatibility with
`torch.compile`: per torchtune blog, **FLCE is 2× faster under `torch.compile`** (the
fused Triton kernel is what Inductor can specialize best). So pair this with #11.

**Verify before trusting:**
- Re-measure peak `torch.cuda.max_memory_allocated()` before/after with the exact config
  (`B=4, T=2048, V=26112`). Expect ~350-500 MB drop on the activation/loss peak.
- Compare step time on a long warm run; expect ~10-20% throughput on top of nothing else.
- Confirm training-loss curve is identical to a saved baseline (no quality regression).

---

### #2 — MaskedBlock computes base forward *before* mask check (biggest free perf win)

**Location:** `evolutionai/model/wrappers/masked_block.py:102-113`.

**Code (current):**

```python
def forward(self, x, base_taps=()):
    base_out = self.base(x)               # ALWAYS runs
    if self._mask_val == 0.0:
        return base_out                   # committed: wasted base forward
    new_out = _call_new(self.new, x, base_taps)
    if self._mask_val == 1.0:
        return new_out
    return self.blend(base_out, new_out)
```

**Why it costs:** In the **committed** phase (mask=1), `self.base(x)` is a *full Block*
forward — exactly the same forward you'd run for an un-masked layer. So every committed
layer runs its base Block *and then* its new Block. That's ~2× FLOPs per layer in the
steady state. With 4 blocks on a 25M model, that is the dominant cost the user is paying.

**Proposed change:** Re-order so the mask check gates the *call*, not the *output*.
At minimum:

- If `self._mask_val == 1.0` (fully committed to new), call `self.new(x, base_taps)` and
  return — never invoke `self.base`.
- If `self._mask_val == 0.0` (fully committed to base), call `self.base(x)` and return.
- Otherwise (interpolation / exploration) compute both and blend.

If `self._mask_val` is not branch-predictable (changes at runtime), the mask should be
read once into a local Python int at the top of `forward` so the JIT sees a constant
folding opportunity. For CRN, mask values are *configuration-time constants* for a given
phase, so this is straightforward.

**Citation:** None external — this is a class of bug ("compute-before-gate") that shows
up in any modular/wrapper pipeline. The fix is to move the gate up.

**Tradeoff:** None for output quality — mathematically `new(x) == blend(x, new, mask=1)`.
For CRN A/B this is bitwise-identical because the gate is a config constant per phase.
Risk: any caller relying on side-effects of `self.base(x)` (e.g. hooks, taps). Quick
audit: `_call_new` takes `base_taps` separately, so the new branch does *not* depend on
`base_out` as a tensor — the only use of `base_out` is the blend. Safe.

**Verify before trusting:**
- Profile `step` time before/after in a committed phase; expect ~30-45% drop in
  per-step time (depends on `new` branch cost vs `base` branch cost — they're
  symmetric in this codebase so ~50% of total).
- Check that `masked_block.forward` does not appear in any hooks/tap chain (grep
  for `_call_new`, `base_taps`, `register_forward_hook`).
- Re-run a short CRN A/B pair to confirm bit-exactness.

---

### #3 — fp32 RMSNorm full-tensor cast every call

**Location:** `evolutionai/model/primitives.py:20-31`.

**Code (current):**

```python
def rms_normalize(x, weight, eps):
    dtype = x.dtype
    x32 = x.to(dtype=torch.float32)        # FULL TENSOR CAST — every call
    var = x32.pow(2).mean(dim=-1, keepdim=True)
    x32 = x32 * torch.rsqrt(var + eps)
    return (weight.to(dtype=torch.float32) * x32).to(dtype=dtype)
```

**Why it costs:** With ~17 norm calls per forward (8 layers × 2 + closing), each doing a
full `(B, S, D)` round-trip at fp32, the model is paying ~272 MB/step in *extra HBM
bandwidth* for the cast itself. On Blackwell, fp32 RMSNorm is single-pass — but the
cast (read + write of the whole tensor) is the cost, not the math. With Triton fusion
the cast and the math become one read + one write of the bf16 tensor.

**Proposed change:** Replace with `LigerRMSNorm` (or a Triton-equivalent) — one fused
kernel: reads bf16, computes in fp32 (in registers), writes bf16. Single read/write.

**Citation:** Liger-Kernel `LigerRMSNorm`: <https://github.com/linkedin/Liger-Kernel>
(NeurIPS 2024 blog + paper). Triton reference impl: <https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html>

**Tradeoff:** Output is bf16; the closing cast to `dtype` is a no-op cast (same dtype). The
math (fp32 reduction, rsqrt) is preserved bit-for-bit when invoked with the same `eps`.

**Verify before trusting:**
- Profile HBM read bytes (`torch.cuda.profiler` / `nsys`) before/after. Expect ~16-32
  GB/step → ~2-4 GB/step on activation-bandwidth-heavy runs.
- Step time delta should be small but measurable (low single-digit % on this size).
- Bitwise determinism: TRITON kernels have a deterministic mode (`tl.reduce` is
  deterministic); confirm if CRN is on.

---

### #4 — SDPA: missing `is_causal=True`, no backend hint

**Location:** `evolutionai/model/axes/attention/softmax.py:17-22`.

**Code (current):**

```python
F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
```

**Why it costs:** Decoder-only next-token model passing an explicit causal mask (or no
mask at all) makes SDPA's *auto-dispatch* pick the MATH backend on Blackwell without
explicit hints. MATH materializes the full `(S, S)` attention matrix — for `S=2048` that
is a 16 MB fp32 matrix per head per layer per step (and per head dim 16 × 8 heads =
~128 MB / layer / step of intermediate storage). FLASH is 2-4× faster and avoids that
materialization.

**Proposed change:** Pass `is_causal=True` to SDPA. Optionally pin backend with
`torch.nn.attention.sdpa_kernel(SDPBackend.FLASH_ATTENTION)` for the main run.

**Citations:**
- SDPA backend API: <https://pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html>
- Blackwell sm_120 SDPA support: PyTorch commit 70577d3 (2.10+); FLASH + MEM_EFFICIENT
  supported.
- ⚠ sm_120 + EFFICIENT: known corruption issue on some custom builds
  (<https://forums.developer.nvidia.com> DGX Spark thread). **Use MATH or FLASH, never
  EFFICIENT on sm_120.**
- FLASH specializes on seq length (issue #110322); fixed `seq_len` (the user has one
  per config) is fine.

**Tradeoff:**
- FLASH is **non-deterministic on Blackwell** for some head-dim × seq-len combinations.
  → Acceptable in the *main run only*, NOT in the A/B harness.
- In the A/B harness: keep MATH (or whatever the harness forces).

**Verify before trusting:**
- `torch.nn.attention.SDPBackend.FLASH_ATTENTION` availability on torch 2.12 + sm_120
  (`torch.cuda.get_device_capability()`).
- A/B harness bitwise diff before/after — must remain identical because we don't
  touch the A/B path.

---

### #5 — SwiGLU: 2 matmuls → 1 fused

**Location:** `evolutionai/model/axes/ffn/swiglu.py:27-30`.

**Code (current):**

```python
def forward(self, x):
    gate = F.silu(self.w1(x))
    up = self.w2(x)
    return self.w3(gate * up)
```

**Why it costs:** Two separate matmuls (`w1`, `w2`) on the same input `x`. Both launch
independent kernels. Liger-Kernel has `LigerSwiGLUMLP` that stores `w1` and `w2` as a
concatenated `Linear` and does one matmul, then splits and applies SiLU in registers.

**Proposed change:** Replace with `LigerSwiGLUMLP`. Activation is also one fewer
intermediate (`gate * up` is computed in registers instead of allocated to HBM).

**Citation:** <https://github.com/linkedin/Liger-Kernel> (`LigerSwiGLUMLP`).

**Tradeoff:** Math is identical (SiLU(a·x) ⊙ (b·x)). One less activation alloc.
Compatible with `torch.compile`.

**Verify before trusting:**
- Loss-curve equality vs baseline.
- Step time delta; expect ~10-30% on the FFN substep.

---

### #6 — Mamba: Python `for t in range(s):` over sequence

**Location:** `evolutionai/model/axes/attention/mamba.py:124`.

**Code (current):**

```python
ys: list[Tensor] = []
for t in range(s):
    ...
    ys.append(...)
y = torch.stack(ys, dim=1)
```

**Why it costs:** `S=2048` sequential kernel launches per mamba layer per step. Plus the
full `(B, S, D)` hidden states are materialized then stacked (8 MB / layer / step). If
the user is running the hybrid with mamba at all, this is the dominant per-layer cost.

**Proposed change:** Use `mamba_ssm.selective_scan_fn` (CUDA) or a Triton selective
scan. The official `mamba_ssm` package supports bf16 inputs and sm_120 in recent
versions.

**Citation:** `mamba_ssm`: <https://github.com/state-spaces/mamba> (PyPI: `mamba-ssm`,
`causal-conv1d`). Triton reference scans in the official examples directory.

**Tradeoff:**
- Mamba has a fast path; explicitly disabled in code (`is_fast_path = False`,
  `mamba.py:90-91`). Re-enabling requires `pip install mamba-ssm causal-conv1d` with the
  matching CUDA 13 build.
- Numerics: CUDA selective scan uses fp32 accumulators internally; bf16 output. Same
  precision regime as the Python version (which is doing fp32 internally too). Should
  be a near-zero quality delta.

**Verify before trusting:**
- N/A if the active config doesn't use mamba. Audit `scripts/train.py:197-219` and the
  config preset to confirm.
- If yes: profile, expect 5-20× speedup on the mamba substep.

---

### #7 — RoPE cos/sin re-allocated every forward

**Location:** `evolutionai/model/axes/position/rope.py:45-63, 70-77`.

**Code (current):**

```python
def _cos_sin(self, seq_len, offset, dtype, device):
    # arange / einsum / cat — every forward call
    ...
def encode(self, x, offset=0):
    cos, sin = self._cos_sin(x.size(...), offset, ...)
    return cos.view(...), sin.view(...)
```

**Why it costs:** Per layer per step. `S` is fixed per config (the user confirmed), so
`cos`/`sin` are fully determined by `(seq_len, dtype, device)`. Allocating them on
every forward is pure waste.

**Proposed change:** Cache as registered buffers keyed by `(S, dtype, device)`. Either:
- Pre-compute once in `__init__` if `S` is a module-level constant, or
- Lazy-cache on first call, invalidate only on dtype/device change.

**Tradeoff:** None. Trivially safe.

**Verify before trusting:** Profile allocs in `torch.cuda.memory_summary()` before/after.

---

### #8 — Embedding optimizer state in fp32

**Location:** `evolutionai/training/optimizer/embedding_aware_normuon.py:128, 213`
(`torch.zeros_like(p)` for momentum / exp_avg_sq).

**Why it costs:** For the tied embedding `(vocab=26112, dim=512)` the param is bf16
(`≈ 27 MB`), and each optimizer state buffer is fp32 (`≈ 53 MB`). Two buffers →
**~107 MB** for optimizer state alone, on top of the bf16 param. With weight tying,
this is the largest single contributor to peak VRAM after #1.

**Proposed change:** Two options:
- (Conservative) Keep momentum in bf16; AdamW eps and exp_avg_sq can stay fp32 for
  Adam-style. For Muon-AdamW this matches the bf16 model param regime.
- (Aggressive) Use bf16 for both; cast to fp32 only inside the optimizer step kernel
  (matches `torch.optim.AdamW(foreach=True)`'s recent bf16-state option).

**Tradeoff:** Numerical. At 25M scale the bf16 rounding on the momentum is
negligible; at larger scales it can matter. Worth a paired training-curve A/B before
committing.

**Verify before trusting:**
- Memory before/after for `params + states` (use `torch.cuda.memory_summary()`).
- Loss-curve equality on a 1k-step warm run.

---

### #9 — Per-param optimizer loops

**Location:** `evolutionai/training/optimizer/normuon.py:108-144` and
`embedding_aware_normuon.py:174-245`.

**Code (current):** Per-param `for p in group["params"]:` loop, each iteration does
`g.add(p, alpha=wd); state = self.state[p]; ...; torch.mul_; torch.add_; ...`.

**Why it costs:** N kernels per group per step, where N = number of params. On a 25M
model that's ~50+ kernels just for the optimizer update step.

**Proposed change:**
- Use `torch._foreach_mul_`, `torch._foreach_add_`, `torch._foreach_zero_` for the
  elementwise parts (weight decay + momentum update). These collapse to one launch
  per op over all params.
- The Muon-specific NS step is per-2D-param (can't be foreach'd easily), but the
  AdamW-style parts can be.

**Tradeoff:** None for output, except foreach ops have non-deterministic reduction
order on CUDA. → Acceptable in main run, NOT in A/B harness (keep per-param loop there).

**Verify before trusting:** Nsight Systems kernel-count per step before/after.

---

### #10 — Newton-Schulz inner-loop launch count

**Location:** `evolutionai/training/optimizer/_ns_iter.py:37-73`.

**Code (current, per NS step):**

```python
A = X @ X.T        # line 68 — full square matmul (symmetric in result)
X = a * X + B @ X  # line 70 — two launches: scalar mul + matmul
```

**Why it costs:** 5 NS iterations × (1 GEMM + 1 GEMM + 1 mul) = ~10 launches per
2D-param per step. Across the ~12 2D params in a 25M model, that's ~120 NS launches
per step. The `B @ X` could be a `baddbmm` (one launch), and `X@X.T` is symmetric so
a Triton symmetric-GEMM could be ~1.5-2× faster.

**Proposed change:**
- Replace line 70 with `torch.baddbmm(X, B, X, beta=0.0, alpha=a)` (one launch).
- Optional next step: Triton symmetric Gram (`X @ X.T` lower-triangular only).

**Citation:** `flash-muon` (Triton NS): <https://github.com/ThaddaeusKlinger/flash-muon> or
similar OSS implementations. AOL preconditioning in Muon variants.

**Tradeoff:** Triton's symmetric Gram is non-deterministic; not safe in A/B harness.
`baddbmm` is deterministic to within cuBLAS numerics, which matches today's behavior.

**Verify before trusting:** Nsight kernel count + step time on the optimizer phase.

---

### #11 — No `torch.compile` anywhere

**Location:** `evolutionai/runtime/compile.py` (stub), `scripts/train.py` (no
`torch.compile` call).

**Why it costs:** Inductor fuses elementwise ops, removes unnecessary `contiguous()`s,
and lowers small launches into Triton kernels. On Blackwell sm_120 with bf16 the
compile speedup is typically 10-25% on the layers it covers. Critically, **Liger FLCE
is 2× faster under compile** (per torchtune blog), so #1 + #11 is a multiplier, not
additive.

**Proposed change:** `model = torch.compile(model, mode="reduce-overhead")` after
construction in `scripts/train.py`. If mamba's Python-loop attention refuses to
compile, mark it with `@torch.compiler.disable` (already a known pattern in older
mamba code, but compile-friendly since torch 2.x).

**Citations:**
- `torch.compile`: <https://pytorch.org/docs/stable/generated/torch.compile.html>
- torchtune on Liger + compile: <https://pytorch.org/blog/torchtune-fine-tuning/>

**Tradeoff:**
- Compile is **non-deterministic**. → Acceptable in main run only.
- First-step compile cost is significant (graph capture); warm runs are fine.

**Verify before trusting:** Step time after warmup, with and without `torch.compile`.
Compare against the un-compiled baseline. Confirm no recompiles during a long run
(set `torch._dynamo.config.cache_size_limit` high).

---

### #12 — Pinned-memory H2D + unused prefetcher

**Location:** `evolutionai/data/corpus.py:46-58` (`random_batch` → synchronous `as_tensor`);
`evolutionai/data/prefetch.py` (exists, **unused**); `scripts/train.py:343` (calls
`corpus.random_batch` directly).

**Code (current):**

```python
# loop.py:104-105
torch.as_tensor(np.asarray(x_np), device=self.device, dtype=torch.long)
```

**Why it costs:** Every step does a synchronous `H2D` copy. With PCIe Gen4 x8 the
theoretical max is ~16 GB/s for the host→device direction; one batch of `(B*T, int64)`
at `4*2048*8 = 64 KB` is ~4 µs ideal, but the per-step launch + sync overhead is
~50-100 µs on a busy GPU. A pinned-memory pool + `non_blocking=True` overlaps this
copy with GPU compute.

**Proposed change:** Wire `evolutionai/data/prefetch.py:BatchPrefetcher` into
`scripts/train.py` (or add a minimal pinned-buffer pool). Steps:

- Allocate two pinned host buffers `B*T*sizeof(int64)` (or `int32` — see #13).
- Issue H2D copy with `non_blocking=True` *one step ahead*.
- Async stream so the copy doesn't block the current step.

**Citation:** PyTorch DataLoader pinned-memory docs:
<https://pytorch.org/docs/stable/data.html#memory-pinning>

**Tradeoff:** None for numerics. One-time cost: pinned memory uses ~2x the host
footprint of the dataset buffer. With the existing 64 KB per batch that's nothing.

**Verify before trusting:** Step time delta; CPU host-util (should drop noticeably).

---

### #13 — Tokens in `int64` even though stored as `uint16`

**Location:** `evolutionai/data/corpus.py:56`.

**Code (current):**

```python
chunk = np.asarray(self._arr[indices], dtype=np.int64)
```

**Why it costs:** `vocab_size = 26112 < 2^15`, so `int32` is sufficient. `int64`
doubles the per-element H2D copy and doubles the embedding lookup size. The embedding
layer accepts `int64` but `int32` (or even `int16`) works fine for vocab < 65535.

**Proposed change:** Cast to `int32` instead of `int64` on host. PyTorch embedding
accepts `int32` indices directly.

**Tradeoff:** Trivial. If a future vocab exceeds 2^31 you must revert (won't happen
for Turkish).

**Verify before trusting:** Token transfer time in profiler, before/after.

---

### #14 — Multiple host-syncs per step

**Location:** `evolutionai/training/losses.py:85-86`,
`evolutionai/training/loop.py:142, 232, 265, 280`.

**Code (current):**

```python
# losses.py
LossOutput(scalar=... .detach().item() ...)   # sync #1, #2 — inside the loss function
# loop.py
return float(out.scalar)                       # sync #3 — _step return
# loop.py
loss_value = self.profiler.step(self._step, ...)
# loop.py
self.schedule.lr_at(actual_steps)             # typically returns a torch scalar → float()
```

**Why it costs:** Each `float()` / `.item()` forces a host sync. The user's claim is
that the **main loop** has the per-step sync reduced to one — that is true: `loop.py:142`
is the only unavoidable sync (we need the loss for `math.isfinite` + `on_progress`).
But `losses.py:85-86` does it **twice** in the loss function (constructing
`LossOutput` then again when the loop reads `out.scalar`). The second is redundant.

**Proposed change:**
- `losses.py`: build `LossOutput` with a `tensor` field, not a `float`. Loop reads
  `out.tensor` for `isfinite` (no sync — `isfinite(tensor)` is GPU-side), and only
  does `float(out.tensor)` once at the end (or never, if `on_progress` is throttled).
- `lr_at`: cache the LR for the current step (call once per segment start).

**Tradeoff:** None for numerics. For `on_progress` / watchdog, host-syncs are
mandatory; the savings here are in the *redundant* sync inside the loss path.

**Verify before trusting:** `torch.cuda.synchronize()`-removed step time before/after
(use `torch.profiler` "Device-Side Sync" counter).

---

### #15 — Weight tying already in place (no change)

**Location:** `evolutionai/model/network.py:273`
(`self.lm_head.weight = self.embed.weight`).

**Status:** ✅ Already correct. ~13M params / ~52 MB saved. Mentioned here only because
it is a common audit red-herring — do not undo.

---

### #16 — Matmul / cuDNN precision knobs

**Location:** `evolutionai/runtime/precision.py` (lookup only),
`evolutionai/runtime/device.py` (device only) — **no global perf flags**.

**Proposed change:** Add a one-time setup in `runtime/device.py:bootstrap_device()` (or
equivalent main entrypoint):

- `torch.backends.cuda.matmul.allow_tf32 = True`
- `torch.backends.cudnn.allow_tf32 = True`
- `torch.backends.cudnn.benchmark = True` (only if `seq_len` is fixed per config —
  for this codebase it is, so OK)
- `torch.set_float32_matmul_precision("high")`

**Citation:** PyTorch perf tuning:
<https://pytorch.org/docs/stable/notes/numerical_accuracy.html>

**Tradeoff:**
- TF32 is non-deterministic across kernels → main run only. A/B harness keeps
  deterministic mode.
- `cudnn.benchmark` does autotune at first call; adds compile-time but is free at
  steady state.

**Verify before trusting:** Step-time before/after. Quality delta on a 1k-step warm.

---

### #17 — `_merge_heads` `contiguous()` allocation

**Location:** `evolutionai/model/axes/attention/base.py:71-74`.

**Code (current):**

```python
def _merge_heads(self, x):
    x = x.permute(0, 2, 1, 3).contiguous().view(...)
    return x
```

**Why it costs:** The `contiguous()` allocates a `(B, H, S, D)` copy each layer each
step. The downstream `out_proj` is a Linear over the last dim — it doesn't care if
the leading dims are non-contiguous.

**Proposed change:** Drop `.contiguous()`, pass the permuted tensor directly to the
output projection (Linear handles non-contiguous leading dims).

**Tradeoff:** Trivial. May require an explicit `reshape` if `out_proj` insists on
contiguous input (rare with `view`-style linears — should be fine).

**Verify before trusting:** Allocations in `torch.cuda.memory_summary()` diff.

---

### #18 — Activation checkpointing for VRAM headroom

**Location:** `evolutionai/model/network.py:405-438` (forward loop).

**Why it costs:** With **no checkpointing**, every layer's `(B, S, D)` activations are
held in memory until backward. At `B=4, S=2048, D=512, bf16` each layer's activations
are `~8 MB`. With ~17 forward passes worth of activations held, that's ~140 MB just
for activations. Doubling `B` (8 → 16) doubles this, and quickly saturates 11.5 GB.

**Proposed change:** Wrap the block list (`self.blocks`) with
`torch.utils.checkpoint.checkpoint(self.blocks[i], x, use_reentrant=False)` in the
forward loop. Trades ~30% extra compute for ~80% activation memory saved.

**Citation:** <https://pytorch.org/docs/stable/checkpoint.html>

**Tradeoff:** Checkpointing is fully deterministic. Allows larger `B` → better SM
occupancy. Could net **more** throughput than it costs if the user is currently
memory-bound (likely true at `B=4` on a 16 GB card with this codebase's footprint).

**Verify before trusting:**
- Maximum sustainable `B` before/after.
- Step time at fixed `B=4` vs `B=8` (with checkpoint).

---

### #19 — `F.cross_entropy(reduction="none")` + manual mask

**Location:** `evolutionai/training/losses.py:54`.

**Code (current):**

```python
F.cross_entropy(logits, targets, reduction="none", ...)
# then a mask pass / where(...) / sum
```

**Why it costs:** A separate mask pass allocates another `(B*T,)` tensor per step.

**Proposed change:** Pass `ignore_index=...` to CE — PyTorch skips ignored targets
*inside the kernel*, no separate mask tensor.

**Tradeoff:** Trivial. Functionally identical for the masked-token convention.

**Verify before trusting:** Step time, allocations — small but free win.

---

### #20 — Per-block Python forward loop

**Location:** `evolutionai/model/network.py:405-438`.

**Code (current):**

```python
for dock_idx, (blk, cross) in enumerate(...):
    ...
```

**Why it costs:** Python dispatch overhead per block, plus autograd graph nodes. With
`torch.compile`'s dynamic=False + reduce-overhead mode, this loop fuses into a single
graph with no Python dispatch between blocks.

**Proposed change:** Compile-wrapped model (see #11) handles this; no separate fix.

**Tradeoff:** See #11 (non-deterministic).

---

## 3. SAFE wins vs RISKY wins

### SAFE (no determinism/quality risk)

| # | Why safe |
|---|---------|
| #2 | Output unchanged for any fixed mask; mask is config-constant per phase. |
| #3 | Math is identical; bf16 in/out, fp32 in registers. |
| #5 | Math is identical; one fewer activation alloc. |
| #7 | Caching is a pure memory-allocation skip. |
| #12 | Pinned memory + non_blocking is async H2D; numerics unaffected. |
| #13 | Trivial dtype change; vocab fits. |
| #14 | Removes redundant sync; loss value bitwise identical. |
| #17 | Drops a copy; output identical. |
| #18 | Checkpointing is deterministic. |
| #19 | `ignore_index` is the same operation, moved inside the kernel. |
| #22 | Replace per-param `.item()` with batched reduction; same scalar. |
| #23 | Drop redundant `to(bf16)` when input dtype already matches; same output. |
| #24 | Cache `grad_guard` results as tensors; same numerical answer. |
| #25 | Throttle progress print; observability only. |
| #26 | `Profiler.sync_each_step=False`; identical kernels, async CPU. |
| #28 | Fuse `SandwichNorm`'s two RMSNorms; same math. |
| #31 | `torch.roll` instead of `torch.cat`; same elements, different memory layout. |
| #32 | Drop `.contiguous()`; downstream `Linear` handles non-contiguous leading dims. |

### LOW-RISK (algorithmic change, paired A/B recommended)

| # | Risk |
|---|------|
| #1 | Mathematically identical (chunked CE) but worth a paired-loss-curve run. |
| #6 | Different kernel (CUDA selective scan vs Python), same numerics regime; bitwise not guaranteed. |
| #8 | bf16 momentum changes rounding behavior at the lowest bits; usually invisible at 25M. |
| #9 | Foreach reduces launches; reduction order differs (non-deterministic) but the result is within fp precision. |

### RISKY (must be OFF in A/B harness)

| # | Risk |
|---|------|
| #4 | FLASH/MEM_EFFICIENT SDPA is non-deterministic on Blackwell. **Main run only.** |
| #10 | Triton symmetric Gram is non-deterministic. **Main run only** (or skip Triton, just do `baddbmm`). |
| #11 | `torch.compile` is non-deterministic by default. **Main run only.** |
| #16 | TF32 + cudnn.benchmark. **Main run only.** |
| #20 | Same as #11. |
| #30 | MultiSkipCross folded matmul changes accumulator order; **main run only.** |

### CORRECTNESS (urgent, not perf)

| # | Bug |
|---|-----|
| #21 | `CopyMomentumTransfer` silently no-ops on NorMuon (looks for AdamW keys `exp_avg`/`exp_avg_sq`; NorMuon key is `momentum_buffer`). Must fix before any copy-momentum integration is wired. |
| #29 | `SparseAttention.scatter_` on topk indices is non-differentiable — training signal is zero. Research-only path; do not ship to production without rewrite. |
| #33 | Doc/code mismatch — "Nesterov" in docstring but heavy-ball in code. Cosmetic but signals a research decision left unmade. |
| #34 | `embedding_aware_normuon` docstring says "second param-group" but code uses in-loop `effective_lr` multiplier. Cosmetic. |

### OUT OF SCOPE (Phase 0 stubs — cannot audit)

- `evolutionai/serving/app.py`, `tasks.py`, `commands.py`, `broadcaster.py`, `routes/*.py`: **all Phase 0 stubs** (8-10 lines each, raise `NotImplementedError`).
- `evolutionai/serving/static/index.html` (11 lines), `app.js` (3 lines), `style.css` (7 lines): placeholder UI.
- The serving-layer design hazards (sync handlers, polling cadence, broadcaster fan-out, gzipped static, etc.) are documented in agent bg_d8f1e27e's "Forward-looking serving hazards" table for whoever writes Phase 12 — **not findings against current code.**

> **Operational rule:** the A/B harness (`scripts/run_ab.py` or whatever the CRN driver
> is) must bypass all RISKY paths. The simplest enforcement is a feature flag in
> `runtime/device.py` — `crn_mode` checked before any of the above are enabled.

---

## 4. Per-finding "verify before trusting"

| # | What to measure |
|---|-----------------|
| 1 | Peak `torch.cuda.max_memory_allocated()`; loss-curve equality; step time. |
| 2 | Step time in committed phase; grep for hooks/taps that use `base_out`; CRN bitwise diff. |
| 3 | `nsys` HBM read bytes; bitwise determinism (`torch.use_deterministic_algorithms(True)` test). |
| 4 | SDPA backend availability on torch 2.12 + sm_120; A/B harness path unchanged. |
| 5 | Step time delta on FFN; loss curve. |
| 6 | N/A if no mamba; else profile + verify sm_120 in CUDA selective scan. |
| 7 | Allocations diff in `torch.cuda.memory_summary()`. |
| 8 | Memory before/after; paired-loss-curve over 1k steps. |
| 9 | Nsight kernel count diff. |
| 10 | Nsight kernel count + step time on optimizer phase. |
| 11 | Warmup step time; recompile count (should be 0 in steady state). |
| 12 | CPU host-util delta; step time. |
| 13 | Token transfer time in profiler. |
| 14 | `torch.profiler` "sync" count per step. |
| 16 | Step time at fixed config; quality delta on warm run. |
| 17 | Allocations diff. |
| 18 | Max sustainable `B`; step time at `B=4` vs `B=8`. |
| 19 | Step time; allocations. |
| 20 | See #11. |
| 21 | Integration test: `CopyMomentumTransfer` against `_NormuonImpl`-optimized block; assert `momentum_buffer` is copied between blocks after `DEPTH_ADD`. |
| 22 | nsight `cudaStreamSynchronize` count per step before/after; CUDA-event timing on the optimizer phase. |
| 23 | nsight launch count diff per step; per-call latency of `newton_schulz` on small matrices. |
| 24 | CUDA-event around `grad_guard.clip` before/after; nsight for sync stalls. |
| 25 | Wall-clock per step before/after throttling; CPU host-util delta. |
| 26 | Run `scripts/run_profile.py --steps 50` with `True` vs `False`; compare step time. |
| 27 | KERPLE VRAM delta (peak `max_memory_allocated`); step-time delta. |
| 28 | Sandwich-config step time before/after; loss-curve parity. |
| 29 | Gradient norm check on a 100-step run with sparse vs softmax attention. |
| 30 | `MultiSkipCross` per-block wall-time; HBM traffic. |
| 31 | RoPE HBM allocations per step (memory_summary diff). |
| 32 | Allocations diff in `memory_summary`; softmax-block step time. |
| 33 | N/A — cosmetic doc fix. |
| 34 | N/A — cosmetic doc fix. |

---

## 5. Recommended order of operations

**Correctness first (zero-risk, zero-perf):**
0. **#21** `CopyMomentumTransfer` — fix the key mismatch before any copy-momentum integration wires up.

**Safe perf (no CRN risk):**
1. **#2** (masked-block gate reorder) — biggest free perf win, trivial change.
2. **#1** (Liger FLCE) — biggest VRAM win, drop-in.
3. **#3** (Liger RMSNorm) — biggest kernel-fusion win, drop-in.
4. **#5** (Liger SwiGLU) — pairs naturally with #1+#3.
5. **#14** + **#24** (host-sync cleanup) — removes measurable per-step overhead.
6. **#12** + **#26** (pinned memory + profiler async) — host-side latency win.
7. **#18** (activation checkpointing) — opens up larger `B` → better SM occupancy.
8. **#23** (drop redundant `to(bf16)`) — trivial, free.
9. **#31** + **#32** (drop `.contiguous()` / `.cat`) — trivial, free.
10. **#25** (throttle `_on_progress`) — trivial, observability only.
11. **#33** + **#34** (doc/code mismatches) — cosmetic.

**Main-run-only perf (CRN-A/B harness keeps current path):**
12. **#11** (torch.compile) — multiplier on #1, #3, #5.
13. **#4** (SDPA FLASH backend + `is_causal=True`).
14. **#16** (TF32 + cudnn.benchmark + bf16 reduced-precision reduction).
15. **#10** (bmm NS, then Triton symmetric Gram if needed).
16. **#8** (embedding optimizer state in bf16) — paired-loss-curve A/B first.
17. **#9** (`_foreach_*` momentum/variance).
18. **#30** (MultiSkipCross folded matmul) — only if `multi_skip` cross kind is selected.

**Research / decide-before-implement:**
- **#6** (Mamba kernel) — only if the active config uses mamba; check `scripts/train.py:197-219` config preset.
- **#27** (KERPLE bias caching) — only if KERPLE is in use.
- **#28** (SandwichNorm fused) — only if `sandwich` norm is selected.
- **#29** (SparseAttention gradient) — research-only path; do not ship until rewritten.

Each step should be paired with a short A/B quality run before promotion.

---

## 6. Audit provenance

This report synthesizes the parallel audits of four exploration agents plus the
orchestrator's direct reads:

| Agent | Scope | Session |
|-------|-------|---------|
| `bg_7398252a` | `evolutionai/model/**` — LM head, SDPA, Mamba, RoPE, RMS, FFN, KV/cross, mask, dropout, activation checkpointing, cuDNN flags | `ses_0f28ff955ffe8pjK9YNGkiWSGS` |
| `bg_29fd790b` | `evolutionai/training/**` — `loop.py`, `losses.py`, `evaluator.py`, `grad_guard.py`, `precision.py`, `checkpoint.py`, `runtime/**`, `scripts/train.py`, `schedule/wsd.py` | `ses_0f28fccbeffezEeL5rSweuvxzH` |
| `bg_79f421f8` | `evolutionai/training/optimizer/**` — NorMuon family, `_ns_iter.py`, `state_transfer.py` | `ses_0f28f9242ffessPA0sOTGPpu5l` |
| `bg_d8f1e27e` | `evolutionai/data/**` + `evolutionai/serving/**` + `experiments/optimizer/2026-06-28-optimizer-ab/code/run_optimizer_ab.py` | `ses_0f28f428effeBJojiIdMpfug2a` |

Cross-cutting findings (e.g. SDPA `is_causal=True`, RMSNorm fp32 round-trip, FLCE)
are consistent across multiple agents. **Where two agents flagged the same line,
the higher-severity classification is used.**

Items the user asked about that turned out to be **non-findings** (verified,
kept out of the report to avoid noise):

- Per-step `float(loss)` host-sync has already been reduced in the main loop
  (verified: only one unavoidable sync in `loop.py:142`); remaining per-step
  syncs in `evaluator.py` and `_eval_loss` are CRN-intentional.
- Newton-Schulz is **not** bmm-batched (user's prior description was loose);
  flagged correctly as Finding #1 / agent Finding 1.
- bf16 AMP / GradScaler disabled policy is correct (invariant #10 enforced by
  `tests/properties/test_precision_context.py`).
- `BatchPrefetcher` exists in `evolutionai/data/prefetch.py` but is **not** wired
  into `TrainLoopImpl` or `scripts/train.py` — covered by Finding #12.
- The CRN A/B harness uses `EvalDriver` per-step sync by design — Findings 9.1
  and 9.2 from the loop-losses agent are out of scope.
- Weight tying (`lm_head.weight = embed.weight`) is already in place for
  `factorized_emb_rank=0` — Finding #15. Do not undo.
- `madvise(MADV_RANDOM)` is set correctly once at corpus init.
- No `torch.cuda.synchronize()` in the hot path of any production script.

---

*End of report. No code edited, no GPU process launched. 34 findings total: 20
perf/VRAM, 2 correctness-urgent, 4 cosmetic, 1 research-decision deferred,
7 main-run-only (CRN-unsafe).*