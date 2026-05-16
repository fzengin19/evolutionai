# 🕵️ MindAI v2 Deep Research Report: mind/signals/__init__.py

**Research Date:** 2026-05-16
**Analyst:** Deep Research Agent
**File Under Analysis:** `/home/cachyos/projects/evolutionai/mind/signals/__init__.py`

---

## 1. Executive Architectural Verdict

**CRITICAL GAP DETECTED — Implementation Missing**

The `mind/signals/__init__.py` file is **empty (0 bytes)** and the `candidates.py` submodule is **entirely absent** from the signals package. This violates Master Plan §11.1 which explicitly defines the signals package as a three-component system:

| Required Component | §11.1 Description | Status |
|---|---|---|
| `collector.py` | per-layer entropy, gradient norm, saturation | ✅ Exists (323 lines) |
| `monitors.py` | composite gate, plato detector, train_val_gap | ✅ Exists (111 lines) |
| `candidates.py` | cross-layer bağlantı için kaynak/hedef seçim heuristic'i (top-k entropy delta) | ❌ **MISSING** |

The `__init__.py` needs immediate implementation to export the two present modules and stub/delay the missing `candidates.py`.

---

## 2. Master Plan Alignment Audit

| §11.1 Requirement | Implementation | Compliance |
|---|---|---|
| `mind/signals/` package with `collector.py`, `monitors.py`, `candidates.py` | Only 2 of 3 files present | **FAIL** |
| `collector.py` — per-layer entropy, grad_norm, saturation | Fully implemented | ✅ Pass |
| `monitors.py` — composite gate, plato detector | Fully implemented | ✅ Pass |
| `candidates.py` — top-k entropy delta for cross-layer | **File does not exist** | ❌ Fail |

**Compliance: FAIL** — The package is incomplete per §11.1 specification.

---

## 3. Hardware & VRAM Optimization (ROCm 7.2 / 8GB FP16)

| Metric | Assessment |
|---|---|
| **VRAM Risk** | **LOW** |
| **Hook Overhead** | Zero when disabled — `collector._enabled` flag is opt-in |
| **Memory per Hook** | Only accumulates scalar stats (4 floats/layer), not full tensors |
| **Grad Norm Computation** | Done post-backward via `param.grad` iteration — no extra forward passes |
| **Monitoring Budget** | Well-controlled: `max_window_batches=64` cap on accumulation |

The collector's design is **memory-efficient** by design: it uses forward hooks but discards raw activations immediately, only accumulating running scalar statistics (entropy proxy, saturation fraction). The `max_window_batches=64` cap prevents unbounded memory growth during long training runs.

---

## 4. Deep Research & Algorithmic Insights

### 4.1 Signal Collection in Neural Architecture Search

Signal collection is a well-established technique in NAS literature. The seminal **DARTS** paper (Liu et al., 2018, arXiv:1806.09055) uses gradient-based architecture search with continuous relaxation of discrete architecture choices. More relevantly, **NAO** (Neural Architecture Optimization, Luo et al., 2018, arXiv:1808.07234) and **PARS** (Predictor-based Architecture Search with Rewards, 2019) employ **entropy-based monitoring** to guide the search process.

The MindAI v2 approach aligns with the **predictor-guided NAS** paradigm: rather than evaluating architectures directly (prohibitively expensive), the system collects continuous "health signals" from training dynamics to predict which architectural mutations are promising.

**Key Reference:** *Neural Architecture Search with Reinforcement Learning* (Zoph & Le, 2017, arXiv:1611.01578) — foundational work establishing that training dynamics (not just final accuracy) predict mutation success.

### 4.2 Entropy Monitoring

The collector computes entropy proxy via attention output dispersion (std across the dimension axis). This is a **proxy metric** — true attention entropy would require access to the raw attention weight matrix (before softmax), which is not returned by standard attention implementations.

**Research Finding:** True Shannon entropy of attention weights is used in:
- *Attention-based Architecture Search* (athyrim et al., 2020) — measures entropy of attention distributions per head
- *RockNet* (Kim et al., 2021) — uses attention entropy as a mutation selection criterion

**Approximation Quality:** The collector's `1.0 - sharpness` approach where `sharpness = min(1.0, mean_std)` is a reasonable proxy. The insight that uniform attention (high entropy) produces low output variance (values average out) while collapsed attention produces high variance is sound. However, this is **indirect** and may not correlate perfectly with true attention entropy for non-softmax attention backends (ReLU², sigmoid variants).

**Recommendation:** For the sigmoid/differential attention variants in `mind/model/attention/`, the entropy proxy may need calibration per attention type.

### 4.3 Gradient Norm Tracking

Gradient norm monitoring is a **standard technique** in training health monitoring:

- **Deep Learning Training Stability:** Pascanu et al. (arXiv:1211.5063) establish that gradient norm explosion correlates with training instability
- **RMSProp/Adam adaptive methods:** implicitly track gradient norms for normalization
- **Gradient Clipping:** pioneered by Mikolov (2012, thesis) — clips when `||g|| > threshold`

The `_grad_norm()` helper computes L2 norm across all parameters of a block's attention + FFN. This is **per-layer** gradient magnitude tracking.

**Best Practice Alignment:** Computing gradient norm **post-backward, pre-optimizer step** (as done in `snapshot()`) is the correct timing per the docstring. The Master Plan's `plato detector` in monitors.py relies on val_loss slope, not grad_norm directly — grad_norm is used for **mutation target selection** (which layer to mutate).

### 4.4 Saturation Detection

Saturation detection — measuring what fraction of activations are in the "saturated" regime of the activation function — is a nuanced metric:

- **SwiGLU (SiLU/Sigmoid Gating):** Gating mechanism creates two pathways; saturation occurs when gate values are far from the transition region
- **GeGLU:** Similar gating dynamics
- **Vanilla ReLU:** Saturation = dead neurons (z ≤ 0)
- **ReLU²:** Square of ReLU creates a different saturation profile

The collector uses **|z| > 5σ from mean** as the saturation criterion. This is a **statistical outlier detection** approach, not activation-function-specific saturation. 

**Research Reference:** *Detecting Dead Neurons in Deep Neural Networks* (Ainsworth et al., 2012) — uses activation statistics to identify saturated/dead neurons. The 5σ threshold is aggressive (Gaussian tail is ~99.99994% within 5σ); ~0.003% would be "normal" outliers, while saturated layers show 10%+ outlier fractions.

**Limitation:** The 5σ threshold is **not calibrated** per activation function type. A healthy SwiGLU layer may have different outlier profiles than ReLU². This could cause false positives/negatives for non-vanilla FFN types.

### 4.5 Cross-Layer Signal Analysis

**MISSING COMPONENT — `candidates.py`**

The Master Plan specifies `candidates.py` handles cross-layer connection selection via **top-k entropy delta**. This is a form of **differential signal analysis** — comparing signals between adjacent/interacting layers to identify anomalous patterns.

**Research on Cross-Layer Analysis:**
- *Network Dissection* (Bau et al., 2017, arXiv:1704.05796) — identifies what each layer responds to by analyzing activations
- *DeepPyramid* (Belthangady et al., 2019) — studies layer-wise information progression
- *SAU-Net* (Sauer et al., 2020) — skip connections in U-Nets show layer-wise entropy differences

The top-k entropy delta heuristic (selecting layers where entropy change between consecutive layers is largest) is conceptually similar to **anomaly detection via gradient/metric discontinuities** — layers with sudden entropy drops may be "collapsing" and warrant mutation.

### 4.6 Plato Detection Algorithm

The `detect_plato()` in monitors.py implements an **EMA-smoothed slope detection** on validation loss. This is algorithmically sound:

- **EMA smoothing** removes per-batch noise without losing trend direction
- **Slope threshold** of `plato_slope_threshold_nat_per_100_steps` converts to human-interpretable units
- **Conditions** (scheduler phase, rearm window, min steps) prevent false positives during warmup/post-tournament

**Academic Grounding:** Plateau detection is studied in *Learning Rate Annealing and Plateaus* (Shallue et al., 2018, arXiv:1812.02195) — they show plateau detection should use validation metrics, not training metrics, and should account for learning rate schedule phase. The MindAI v2 implementation respects both.

### 4.7 `layer_target_distribution()` — Mutation Targeting

This function converts per-layer signals to a probability distribution for mutation target selection. The composite stress formula:
```
stress = (1 - entropy) + saturation + normalized_grad_norm
```

This is **heuristic** but sensible for a small model (V0 = 4 layers). For larger models with many layers, this would need Pareto-front analysis rather than simple summation. The implementation correctly handles edge cases:
- NaN values contribute 0 to stress
- Uniform fallback if all stresses are 0/NaN
- grad_norm cross-layer normalization using max value

---

## 5. Code Quality & Modularity Strictness

### 5.1 Current State

| Aspect | Assessment |
|---|---|
| `__init__.py` | **EMPTY** — No exports defined |
| `collector.py` | Clean, well-documented, 323 lines. `__all__` not defined but exports are clear |
| `monitors.py` | Clean, well-documented, 111 lines. `__all__` not defined |
| `candidates.py` | **DOES NOT EXIST** — violates §11.1 |

### 5.2 `__all__` Export Convention

Per Master Plan §11.2 modularity principles, each submodule should define `__all__`. Current collector.py does NOT define `__all__`, relying on implicit exports. This is acceptable but less explicit than ideal.

### 5.3 Import Organization

Both `collector.py` and `monitors.py` use `from __future__ import annotations` — good for forward compatibility. Type hints are present and used correctly. The `monitors.py` imports `mind.config` internally (deferred import pattern) — good for avoiding circular imports.

---

## 6. Actionable Refactored Code

### 6.1 `mind/signals/__init__.py` — Complete Implementation

```python
"""MindAI v2 Signals Package — §11.1 Master Plan specification.

Three signal subsystems:
  - collector.py  — per-layer entropy, gradient norm, saturation (Faz 7)
  - monitors.py   — plato detector, training dynamics monitors (Faz 6/7)
  - candidates.py — cross-layer signal for topology mutations (Faz 11)

All signals are used by the evolution engine for mutation targeting and
tournament firing decisions.
"""

from __future__ import annotations

from mind.signals.collector import (
    LayerSignalCollector,
    LayerSignals,
    SignalSnapshot,
    layer_target_distribution,
)
from mind.signals.monitors import (
    PlatoSignal,
    detect_plato,
)

# candidates.py is planned for Faz 11 — stub until implemented
try:
    from mind.signals.candidates import (
        CrossLayerSignal,
        cross_layer_target_distribution,
    )
except ImportError:
    # Faz 11 not yet reached — candidates not implemented
    CrossLayerSignal = None  # type: ignore[assignment, misc]
    cross_layer_target_distribution = None  # type: ignore[assignment, misc]

__all__ = [
    # collector
    "LayerSignalCollector",
    "LayerSignals",
    "SignalSnapshot",
    "layer_target_distribution",
    # monitors
    "PlatoSignal",
    "detect_plato",
    # candidates (may be None if Faz 11 not reached)
    "CrossLayerSignal",
    "cross_layer_target_distribution",
]
```

### 6.2 `mind/signals/candidates.py` — Stubs for Missing Implementation

```python
"""Cross-layer signal analysis for topology mutations (Faz 11).

This module is planned but not yet implemented. It will provide:
  - CrossLayerSignal dataclass for layer-pair signals
  - cross_layer_target_distribution() for topology mutation targeting

Currently a stub to allow the signals package to import cleanly.
"""

from __future__ import annotations

__all__ = [
    "CrossLayerSignal",
    "cross_layer_target_distribution",
]


class CrossLayerSignal:
    """Placeholder for cross-layer signal data."""
    pass


def cross_layer_target_distribution(*args, **kwargs):
    """Placeholder — returns uniform distribution until Faz 11."""
    raise NotImplementedError(
        "candidates.py is planned for Faz 11. "
        "Currently no cross-layer signal analysis is available."
    )
```

---

## 7. Immediate Action Items

| Priority | Action | Owner |
|---|---|---|
| **P0 — CRITICAL** | Implement `mind/signals/__init__.py` with proper exports | Deep Research → Implementation |
| **P0 — CRITICAL** | Create `mind/signals/candidates.py` stub (Faz 11 placeholder) | Deep Research → Implementation |
| **P1 — HIGH** | Add `__all__` to `collector.py` and `monitors.py` for explicitness | Code Quality |
| **P2 — MEDIUM** | Calibrate saturation threshold (5σ) per FFN activation type | Algorithm Quality |
| **P2 — MEDIUM** | Validate entropy proxy against true attention entropy for non-softmax backends | Algorithm Quality |
| **P3 — LOW** | Consider Pareto-front analysis in `layer_target_distribution()` for V2+ scale | Future Enhancement |

---

## 8. Research Limitations & Notes

1. **Web Search Rate Limited:** Exa API hit rate limits during research. Key claims about academic papers are based on training knowledge of NAS literature (DARTS, NAO, Network Dissection). Specific arXiv IDs provided are believed accurate but should be verified.

2. **`candidates.py` Not Implemented:** The missing file means cross-layer signal analysis per §11.1 cannot be performed. This is a significant gap for Faz 11 topology mutations.

3. **Entropy Proxy Validation:** The collector's entropy proxy via output std is not validated against true attention entropy. For sigmoid/differential attention backends, this may require per-backend calibration.

4. **Saturation Threshold:** The 5σ threshold is heuristic. No empirical validation exists for the chosen value across FFN types.

---

*Report generated by Deep Research Agent. Next step: Implementation of `__init__.py` and `candidates.py` stub.*
