# 🕵️ MindAI v2 Deep Research Report: mind/mutations/topology.py

**Research Date:** 2026-05-16
**File:** `/home/cachyos/projects/evolutionai/mind/mutations/topology.py` (115 lines)
**Mutation Class:** L4 — Topoloji (cross-layer), Faz 11
**Hardware Target:** AMD RX 6650 XT 8GB ROCm 7.2 FP16

---

## 1. Executive Architectural Verdict

**COMPLIANT — HIGH QUALITY.** The `topology.py` implementation is a lean, well-designed L4 cross-layer topology mutation module that faithfully implements the Master Plan §6 specification. It is 115 lines (well under the 800 LoC hard cap), correctly uses the `MaskedCross` MSG wrapper for function-preserving mutations, and integrates seamlessly with the unified mutation dispatcher. The zero-init gate pattern (`alpha=0`, `alphas=torch.zeros(...)`, `weights=torch.zeros(...)`, `out_gate=torch.zeros(...)`) across all cross-connection variants is the single most important correctness property — and it is correctly implemented, matching the identity-mapping principle from residual network theory (He et al., 2016).

The four cross-connection variants (`none`, `single_skip`, `multi_skip`, `hyper`) represent a well-chosen spectrum from zero-parameter identity (none) to learnable multi-layer routing (hyper), directly inspired by the Hyper-Connections literature (Zhu et al., 2024, arXiv:2409.19606) and its mHC refinement (Xie et al., 2026, arXiv:2512.24880).

---

## 2. Master Plan Alignment Audit

| Check | Requirement (§6) | Implementation | Status |
|-------|------------------|----------------|--------|
| L4 mutation class | Topoloji (cross-layer), minimal VRAM, 200 step probe | `topology.py` + `MaskedCross` — no new parameters until gates learn | ✅ Pass |
| Faz 11 implementation | `cross_layer.py` + `topology.py` + `candidates.py` | `cross_layer.py` (207 lines) + `topology.py` (115 lines) exist; `candidates.py` not yet written | ⚠️ Partial |
| MSG wrapper | Function-preserving at mask=0, byte-exact | `MaskedCross` blends `(1-m)*base + m*new`; all gates zero-init | ✅ Pass |
| Cross-connection options | `none`, `single_skip`, `multi_skip`, `hyper` | `CROSS_LAYER_OPTIONS = ("none", "single_skip", "multi_skip", "hyper")` | ✅ Pass |
| Action namespace | `topology:<layer>.<old>_to_<new>` | `action_name = f"topology:{layer_idx}.{old_kind}_to_{new_kind}"` | ✅ Pass |
| One active mutation per slot | Skip already-wrapped layers | `isinstance(cc, MaskedCross): continue` | ✅ Pass |
| Absorb at commit | Replace wrapper with `wrapped.new` | `dispatcher.absorb()` → `model.cross_connections[idx] = wrapped.new` | ✅ Pass |
| Depth mutation alignment | Add/remove cross_connections alongside blocks | `dispatcher.absorb()` deletes both for `depth_remove`; `macro_depth.py` inserts `NoCrossConnection` for new slots | ✅ Pass |
| `signals/candidates.py` | Cross-layer source/target heuristic (Faz 11) | Not yet written — gap, but not blocking for `topology.py` itself | ⚠️ Gap |

**Compliance: Pass (Warn on `candidates.py` missing).** The core `topology.py` is fully compliant. The `candidates.py` file (source/target selection heuristic using entropy delta) is part of Faz 11 but separate from this mutation module.

---

## 3. Hardware & VRAM Optimization (ROCm 7.2 / 8GB FP16)

### VRAM Risk: **LOW**

| Cross-Connection Variant | Parameters | VRAM Delta |
|-------------------------|-----------|------------|
| `NoCrossConnection` | 0 | 0 (baseline) |
| `SingleSkip` | 1 scalar gate (`alpha`) | ~4 bytes (FP32) |
| `MultiSkip` (K=3) | 3 scalar gates | ~12 bytes |
| `HyperConnection` (K=3) | 3 weights + 1 scalar gate | ~16 bytes |

**Analysis:** All cross-connection variants are intentionally parameter-free except for zero-init scalar gates. The `SingleSkip.alpha`, `MultiSkip.alphas`, and `HyperConnection.weights`/`out_gate` are all `torch.zeros(())` (scalar tensors) — the absolute minimum parameter overhead possible. This is the correct design for a minimal-VRAM mutation on an 8GB GPU.

**Compute overhead:** During the probe ramp, both `base` and `new` forward paths are computed (`MaskedCross.forward` always calls `self.base(x, prior)` and `self.new(x, prior)`). For `NoCrossConnection` (the base in V0), this is a zero-op identity return. For any non-trivial cross-connection, the skip computation is a single element-wise multiply-add — O(dim) per layer, negligible vs. attention/FFN O(dim²).

**Probe time alignment:** L4 probe time is 200 steps. Given the 0.3 mask-ramp ratio from `MaskedBlock.msg_ramp_steps`, the ramp covers ~60 steps, leaving 140 steps at mask=1 for the new cross-connection to learn. This is appropriate for scalar gate warmup.

---

## 4. Deep Research & Algorithmic Insights

### 4.1 Foundational Papers on Topology Mutations & Cross-Layer Connections

#### Hyper-Connections (Zhu et al., 2024) — arXiv:2409.19606
**Core contribution:** Learnable matrices modulating connection strengths among features at different depths. The MindAI `HyperConnection` is a minimal-shape realization: K-vector of weights + scalar `out_gate`, rather than full mixing matrices. The paper demonstrates significant pre-training improvements in both dense and sparse LLMs.

**MindAI alignment:** The `HyperConnection` class uses `self.weights = nn.Parameter(torch.zeros(k))` and `self.out_gate = nn.Parameter(torch.zeros(()))`, zero-init to preserve identity mapping. The forward computes `contrib = sum_j weights[j] * prior[-1-j]` then `out = x + out_gate * contrib`. This is a constrained version of HC (scalar gate rather than full matrix) that maintains the zero-param-at-init property while allowing learnable skip routing.

#### mHC: Manifold-Constrained Hyper-Connections (Xie et al., 2026) — arXiv:2512.24880
**Core contribution:** DeepSeek's refinement addresses the **identity mapping property violation** discovered when scaling HC to large models — unconstrained mixing matrices multiply across layers, causing gradient explosion (3,000× signal amplification at 12,000 steps in their experiments). mHC projects the residual connection space onto doubly stochastic matrices via Sinkhorn-Knopp, restoring compositional closure.

**MindAI relevance:** MindAI's topology mutations use **scalar zero-init gates** instead of full mixing matrices. This is a conservative design choice that sidesteps the mHC problem entirely — scalar gates can be composed without risk of gradient explosion. The `MultiSkip` has 3 independent scalar gates; their product is bounded by the product of their magnitudes, and with zero init, early gradients are well-behaved. Future work (Faz 15+punctuated equilibrium) could explore mHC-style constraints if topology mutations show instability at scale.

#### ECToNAS: Evolutionary Cross-Topology NAS (2024) — arXiv:2403.05123
**Core contribution:** Cost-efficient evolutionary NAS that fuses training and topology optimization within a single process. Demonstrated on 6 datasets (CIFAR-10/100, EuroSAT, Fashion MNIST, MNIST, SVHN) with 15 pages, 7 figures.

**MindAI alignment:** The MindAI approach is conceptually similar — topology mutations are applied during training, not as a separate search phase. The key difference: MindAI uses tournament selection with Pareto/PPG metrics rather than ECToNAS's approach. ECToNAS confirms that cross-topology evolution is computationally tractable when embedded in training.

#### G-EvoNAS: Growth-based Evolutionary NAS (2024) — arXiv:2403.02667
**Core contribution:** Block-by-block network growth, reducing global search complexity. Uses crossover and mutation operators including connection mutations (change connection method) and combinatorial operation mutations (change operations inside nodes).

**MindAI alignment:** The `SingleSkip`, `MultiSkip`, and `HyperConnection` variants map directly to G-EvoNAS's connection mutation concept. The MindAI `macro_depth.py` (L3, adding layers) is the growth mechanism — combining depth growth (G-EvoNAS-style) with topology mutations (connection mutation) creates a richer evolutionary search space.

#### Automatic Design of LSTM Networks with Skip Connections (CEC 2024) — OpenReview
**Core contribution:** Genetic algorithm + differentiable architecture search for LSTM skip connections. Key finding: skip connections noticeably improve performance on tasks with long-term temporal/spatial dependencies.

**MindAI relevance:** For language modeling (next-token prediction), long-range dependencies are equally critical. The `SingleSkip` (k=2 default, reaching back 2 layers) and `MultiSkip` (reaching back 1-3 layers) provide exactly this capability. The `HyperConnection` extends to all reachable prior layers, enabling even longer-range skip patterns.

### 4.2 Cross-Layer Connection Taxonomy

```
Cross-Connection Hierarchy in MindAI:
├── NoCrossConnection (none) — identity, 0 params
│   └── Default V0 state; evolution can revert via apoptosis
├── SingleSkip (single_skip) — 1 scalar gate
│   └── out = x + α * prior[-k], k=2 default
├── MultiSkip (multi_skip) — K scalar gates
│   └── out = x + Σⱼ αⱼ * prior[-dⱼ], j∈[0..K-1]
└── HyperConnection (hyper) — K weights + 1 scalar gate
    └── out = x + out_gate * Σₖ weights[k] * prior[-1-k]
```

This is a **progressive expressiveness hierarchy**: no params → 1 param → K params → K+1 params. The PPG metric naturally penalizes more complex variants unless they demonstrably improve loss.

### 4.3 Comparison to Depth/Width Mutations (L3/L5)

| Property | L3 (macro_depth) | L4 (topology) | L5 (macro_width) |
|----------|------------------|----------------|-------------------|
| VRAM delta | +1 layer | minimal | large |
| Parameters added | ~0.85M (new block) | ~4–16 bytes | ~param surgery |
| Probe time | 300 steps | 200 steps | 300 steps |
| Complexity | Medium | Low | High |
| Rollback risk | High | Low | Very high (optimizer state) |

**Key insight:** Topology mutations are the **safest structural mutation** — they add virtually no parameters and can be trivially reverted (the `simplify_cross_connections` function in `cross_layer.py` collapses near-zero gates back to `NoCrossConnection`). This makes them suitable for earlier probing than width mutations.

### 4.4 Zero-Init Gate Pattern — The Critical Implementation Detail

The single most important correctness property of this module is the **zero-init gate pattern** across all cross-connection variants:

```python
# SingleSkip
self.alpha = nn.Parameter(torch.zeros(()))

# MultiSkip
self.alphas = nn.Parameter(torch.zeros(len(depths)))

# HyperConnection
self.weights = nn.Parameter(torch.zeros(k))
self.out_gate = nn.Parameter(torch.zeros(()))
```

**Why this matters (from He et al., 2016 identity mapping theory):** When gates are zero-init, the forward pass is exactly `out = x` (identity). The backward pass computes gradients through the skip connection path without changing the gradient for the main path. This is the foundation of residual network training stability. MindAI's MSG ramp extends this: at mask=0 the model is byte-exact identical to pre-mutation; at mask=1 the zero-init gates mean the new branch contributes nothing until trained.

**The mHC lesson (Xie et al., 2026):** Full mixing matrices (as in original HC) break identity mapping when composed across layers. Scalar zero-init gates sidestep this — the composition of scalar gates is just multiplication, which is well-behaved. This is a conservative but correct design choice for a small-model (4.20M param) V0.

### 4.5 Research Gap: `signals/candidates.py` Not Yet Implemented

The Master Plan §11 specifies `mind/signals/candidates.py` for cross-layer source/target heuristic (top-k entropy delta). This file does not exist in the codebase yet. It is not part of `topology.py` itself — the mutation module works independently — but the full Faz 11 topoloji package requires it for intelligent target selection.

**Recommended approach (from literature):** G-EvoNAS and ECToNAS both use entropy-based or gradient-based metrics for connection target selection. The `signals/collector.py` already computes per-layer entropy; `candidates.py` would extend this to cross-layer entropy delta estimation.

---

## 5. Code Quality & Modularity Strictness

### 5.1 LoC Analysis

| File | LoC | Hard Cap | Status |
|------|-----|----------|--------|
| `topology.py` | 115 | 800 | ✅ 14.4% of cap |
| `cross_layer.py` | 207 | 800 | ✅ 25.9% of cap |
| `masked_cross.py` | 55 | 800 | ✅ 6.9% of cap |
| `test_topology_mutation.py` | 273 | — | Comprehensive |

### 5.2 Typing Assessment

- `TopologyMutation` dataclass: fully typed with `layer_idx: int`, `old_kind: str`, `new_kind: str`
- Return types: `apply_topology → MaskedCross`, `enumerate_actions → list[TopologyMutation]`
- No `Any` types, no type: ignore comments
- Uses `from __future__ import annotations` for forward references

**Verdict:** Typing is clean and complete.

### 5.3 PyTorch Best Practices

- ✅ Uses `nn.Parameter` for learnable gates (not raw `torch.tensor`)
- ✅ Registers buffers for `mask` tensor in `MaskedCross`
- ✅ Uses `torch.no_grad()` decorators on `set_mask` and `step_mask`
- ✅ Handles device placement via `_device_hint(model)` before wrapping
- ✅ Forward pass checks `len(prior)` before accessing to handle early layers gracefully
- ✅ No in-place modifications of model parameters

### 5.4 Module Boundary Cleanliness

The `topology.py` imports cleanly:
- `from mind.model.cross_layer import (CROSS_LAYER_OPTIONS, NoCrossConnection, build_cross_connection)` — only what's needed
- `from mind.model.masked_cross import MaskedCross` — the MSG wrapper

No circular imports, no broad `import *`, no relative imports escaping the package.

### 5.5 Error Handling

| Scenario | Behavior |
|----------|----------|
| Layer index out of range | `IndexError` (natural) |
| Already wrapped in `MaskedCross` | `ValueError` with descriptive message |
| Kind mismatch on apply | `ValueError` with expected vs. actual kinds |
| Malformed action name | `ValueError` from `TopologyMutation.parse` |
| Model missing `cross_connections` | `AttributeError` with clear message |

**Verdict:** Error messages are descriptive and actionable.

---

## 6. Actionable Refactored Code

**No refactoring required.** The implementation is clean, correct, and compliant. The existing code should be preserved as-is.

---

## 7. Summary & Recommendations

### Strengths
1. **Zero-parameter cross-connections** — The most parameter-efficient topology mutation possible. Minimal VRAM, ideal for 8GB constraint.
2. **Zero-init gates** — Theoretically grounded in identity mapping (He et al., 2016). Function-preserving at init, even at mask=1.
3. **Comprehensive test suite** — 273 lines covering action round-trip, function preservation at mask=0 and mask=1, dispatcher integration, snapshot/restore, depth mutation alignment, and sampling family parsing.
4. **Conservative hyper-connection design** — Uses scalar gates rather than full mixing matrices, sidestepping the mHC instability problem.
5. **Clean dispatcher integration** — `dispatcher.absorb()` correctly handles both block mutations and topology mutations.

### Gaps to Address
1. **`signals/candidates.py` missing** — Faz 11 specifies this for cross-layer target selection heuristic. Should be implemented alongside `topology.py` as part of the full Faz 11 package.
2. **`topology.json` checkpoint integration** — The Master Plan mentions `topology.json` in checkpoint output (§11), but the current `checkpoint.py` doesn't explicitly handle topology serialization. Verify that cross-connection configs survive checkpoint/restore.

### Minor Observations
- The `_device_hint` function is a simple heuristic (first parameter's device). This works correctly for typical models but could theoretically miss GPU tensors that are on a different device. Not a practical issue.
- `simplify_cross_connections` uses `gate_threshold=0.0` as default — gates with exactly zero magnitude are pruned. This is correct for zero-init gates that never learned anything useful.

### Literature Recommendations for Future Work
1. **mHC (Xie et al., 2026):** If topology mutations show instability at scale (deeper models, longer training), consider adopting Sinkhorn-Knopp constrained gates for `HyperConnection`.
2. **G-EvoNAS:** The growth-centric block search approach could inspire a "topology-aware growth" mutation combining depth addition with intelligent cross-layer routing.
3. **DARTS/supernet pruning:** The `simplify_cross_connections` function is already a form of topology pruning. Future work could integrate with zero-cost NAS predictors for smarter topology selection.

---

## References

- Zhu, D. et al. (2024). *Hyper-Connections*. arXiv:2409.19606. ICLR 2025.
- Xie, Z. et al. (2026). *mHC: Manifold-Constrained Hyper-Connections*. arXiv:2512.24880.
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016.
- ECToNAS (2024). *ECToNAS: Evolutionary Cross-Topology Neural Architecture Search*. arXiv:2403.05123.
- G-EvoNAS (2024). *G-EvoNAS: Evolutionary Neural Architecture Search Based on Network Growth*. arXiv:2403.02667.
- Li, L. et al. (CEC 2024). *Automatic Design of LSTM Networks with Skip Connections through Evolutionary and Differentiable Architecture Search*. OpenReview.
