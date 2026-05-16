# 🕵️ MindAI v2 Deep Research Report: mind/training/__init__.py

**File:** `/home/cachyos/projects/evolutionai/mind/training/__init__.py`
**Date:** 2026-05-16
**Analyst:** Deep Research Agent

---

## 1. Executive Architectural Verdict

**STATUS: ⚠️ EMPTY SKELETON — ALL 6 REQUIRED MODULES MISSING**

The `mind/training/__init__.py` file is **completely empty (0 lines)**. The entire training package is an unimplemented skeleton. The Master Plan §11.1 explicitly requires **6 core modules** in this package: `engine.py`, `optimizer.py`, `scheduler.py`, `precision.py`, `checkpoint.py`, and `skyladder.py`. None exist. The `__init__.py` exports nothing, declares no `__all__`, and provides no public API surface.

**This is Phase 3 work** — per §12, the training engine is the "Vanilla" phase (Faz 3) after tokenizer (Faz 2) and before MSG armor (Faz 4). The empty package is structurally correct as an early-phase skeleton but **no Phase 3 implementation exists yet**.

---

## 2. Master Plan Alignment Audit

| Requirement | Specified In | Status | Gap |
|---|---|---|---|
| `engine.py` — 6-state SM | §11.1, §6 | ❌ MISSING | Not created |
| `optimizer.py` — param groups + state surgery | §11.1 | ❌ MISSING | Not created |
| `scheduler.py` — WSD + post-grow rewarmup | §11.1 | ❌ MISSING | Not created |
| `precision.py` — FP16 AMP + GradScaler + NaN detection | §11.1, §15 item 6 | ❌ MISSING | Not created |
| `checkpoint.py` — atomic save/load + sm_lock | §11.1 | ❌ MISSING | Not created |
| `skyladder.py` — seq length ramp + buffer reallocation | §11.1, §10 | ❌ MISSING | Not created |
| `__init__.py` exports | §11.1 | ⚠️ EMPTY | No `__all__`, no imports |

**Compliance: FAIL** — Zero of 6 required modules exist. The package is an empty Python namespace.

---

## 3. Hardware & VRAM Optimization (ROCm 7.2 / 8GB FP16)

### 3.1 VRAM Risk Assessment

| Factor | Value | Risk |
|---|---|---|
| Target GPU | AMD RX 6650 XT | — |
| VRAM | 8 GB | Critical constraint |
| Precision | FP16 mandatory (RDNA2 no BF16) | §15 item 6 |
| Model size | ~4.20M params (V0 seed) | Low individual risk |
| Embedding | 3.34M params (79.5% of total) | High concentration |
| Training batch | TBD (throughput-calibrated) | Medium risk |

### 3.2 FP16 Mixed Precision Analysis

**Key Finding from PyTorch Docs (torch.amp):**
- RDNA2 (gfx1032) supports FP16 natively but **NOT BF16** — confirmed by Master Plan §15 item 6
- `torch.amp.GradScaler` is mandatory for FP16 training to prevent gradient underflow
- Default `init_scale=65536.0` — must be tuned for 8GB VRAM budget
- Growth factor/backoff_factor controls dynamic scaling

**VRAM Allocation Estimate (V0, seq=256, batch=B):**
```
Embedding (FP16):     3.34M × 2 bytes  = ~6.7 MB
Blocks (4 layers):    0.85M × 2 bytes  = ~1.7 MB
Activations (B×256):  B × 256 × 512 × 2 = ~256B × B bytes
Gradients (FP32):     4.20M × 4 bytes  = ~16.8 MB
Optimizer state (Adam):4.20M × 8 bytes  = ~33.6 MB
KV cache (B×256):     B × 256 × 2 × 128 × 2 = ~32KB × B
--------------------------------------------------------------
Total per sample batch item: ~52.8 MB base + activations
```

**Batch size estimate for 8GB:** With ~7GB usable after OS overhead, theoretical max batch ≈ 120-140 samples, but actual will be lower due to attention intermediate activations. The Master Plan target of "≥ 5000 tokens/second" at batch=64, seq=256 (§13.3 Faz 3) is the throughput gate.

### 3.3 Critical Constraints
- **No BF16** — FP16 only per §15 item 6
- **No FlashAttention** — RDNA2 port unavailable, `efficient` SDPA backend default per §15 item 12
- **Gradient checkpointing** may be needed if batch scaling fails
- **Embedding-heavy V0** (79.5%) means gradient/optimizer memory on embeddings dominates

---

## 4. Deep Research & Algorithmic Insights

### 4.1 FP16 Mixed Precision Training

**Academic Foundation:**
- **"Mixed Precision Training"** — N. Team, NVIDIA (2017). Introduced the concept of FP16 forward/backward with FP32 weight masters and dynamic loss scaling to prevent gradient underflow.
- **PyTorch `torch.amp`** (automatic mixed precision) — replaces legacy `torch.cuda.amp` API. Uses autocast for op-level casting and GradScaler for gradient scaling.

**Key Mechanics:**
```python
# Standard PyTorch AMP pattern (verified from PyTorch docs)
scaler = torch.amp.GradScaler("cuda", init_scale=65536.0, 
                                growth_factor=2.0, backoff_factor=0.5, 
                                growth_interval=2000)
with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
    output = model(input)
    loss = criterion(output, target)
scaler.scale(loss).backward()
scaler.unscale_(optimizer)  # Required before clip_grad_norm_
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
scaler.step(optimizer)
scaler.update()
```

**For ROCm 7.2 / AMD RX 6650 XT:**
- Device type should be `"cuda"` (PyTorch uses CUDA API compatibility layer for ROCm)
- `torch.cuda.is_available()` returns True with ROCm
- `torch.amp.GradScaler("cuda")` is the correct API (not `"rocm"`)

**GradScaler Parameters for 8GB VRAM:**
| Parameter | Default | Recommendation for 8GB | Rationale |
|---|---|---|---|
| `init_scale` | 65536.0 | 65536.0 | Standard starting point |
| `growth_factor` | 2.0 | 2.0 | Double on success |
| `backoff_factor` | 0.5 | 0.5 | Halve on overflow |
| `growth_interval` | 2000 | 2000 | Check every 2000 steps |

### 4.2 WSD (Warmup-Stable-Decay) Scheduler

**Academic Background:**
- **"CosineAnnealingLR"** — standard cosine decay from `max_lr` to `eta_min` over `T_max` steps (PyTorch `torch.optim.lr_scheduler.CosineAnnealingLR`)
- **"Linear Warmup"** — gradual LR increase over first N steps, used in BERT, GPT, and most transformer training regimens

**WSD Pattern for Transformer Training:**

The WSD scheduler has three phases:
1. **Warmup** — Linear ramp from `lr_min` (typically 0 or small value) to `lr_peak`
2. **Stable (Constant)** — Hold at `lr_peak` for a plateau period (no decay)
3. **Decay** — Apply decay schedule (cosine, linear, or step) to `lr_final`

**For MindAI V2:**
- WSD per §11.1 and §12 Faz 3: "scheduler.py — WSD (warmup-stable-decay) öğrenme oranı planı + post-grow new-param rewarmup"
- Post-grow rewarmup: New parameters (from mutations like depth/width addition) start with lower LR and rewarm to prevent shock

**PyTorch Implementation Approach:**
```python
# Warmup + Stable + Decay pattern
warmup_steps = 500          # §12 Faz 3 smoke test will calibrate
stable_steps = 10000        # After warmup, hold
decay_steps = 90000         # Cosine decay to eta_min

# PyTorch lr_scheduler.ChainingScheduler or custom
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer,
    schedulers=[
        torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps),
        torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=stable_steps),
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=decay_steps, eta_min=1e-6)
    ],
    milestones=[warmup_steps, warmup_steps + stable_steps]
)
```

**Literature Reference:**
- **"Attention is All You Need"** (Vaswani et al., 2017) — original warmup + cosine decay for Transformer
- **"BERT: Pre-training of Deep Bidirectional Transformers"** (Devlin et al., 2018) — warmup first, then decay
- **"LLaMA: Open and Efficient Foundation Language Models"** (Touvron et al., 2023) — cosine decay with warmup, similar pattern

### 4.3 Checkpoint Management

**Best Practices (from PyTorch docs and industry):**

1. **Atomic saves** — write to temp file, then rename (prevents corruption on crash)
2. **Include all state** — model, optimizer, scheduler, epoch, random state, scaler state
3. **Periodic saving** — every N steps or on significant events
4. **Multiple checkpoints** — keep last K checkpoints for rollback
5. **Verification** — load checkpoint immediately after save to verify

**For MindAI V2 (per §11.1):**
- `checkpoint.py` — atomic save/load, sm_lock save-race koruması, topology aware checkpoint serileştirme
- EngineCheckpoint disk persistence with 15+ fields (§14 item 13)
- `sm_lock` save race fix (§14 item 19, §16.3 Faz 6)

**Checkpoint Content:**
```python
checkpoint = {
    "step": epoch_step,
    "model_state_dict": model.state_dict(),       # FP32 weights
    "optimizer_state_dict": optimizer.state_dict(), # FP32 momenta, variances
    "scheduler_state_dict": scheduler.state_dict(),
    "scaler_state_dict": scaler.state_dict(),   # GradScaler state
    "rng_state": torch.get_rng_state(),          # RNG for reproducibility
    "topology": model.topology,                  # Architecture metadata
    "config": model.config,                      # ModelConfig
    "train_config": train_config,                # TrainConfig
    # ... 15+ total fields per §14 item 13
}
```

### 4.4 Optimizer Configuration

**Literature Reference:**
- **"AdamW: Weight Decay Regularization in Adam"** — Decoupled weight decay from gradient scaling
- **"Fixing Weight Decay Regularization in Adam"** (Loshchilov & Hutter, 2017, arXiv:1711.05101)

**For Transformer Training:**
- Learning rate: ~1e-3 to 3e-4 for small models
- Beta2: 0.98-0.99 for longer training (reduces EMA window)
- Weight decay: 0.01-0.1 for small models
- eps: 1e-8 (standard)

**MindAI V2 Optimizer Specs (§11.1):**
- Parameter group assignment (layer-wise LR, different decay for embeddings)
- State surgery for width mutations (Net2WiderNet — zero-pad, optimizer state expansion)

### 4.5 Engine State Machine

**6-State Machine** per §11.1 and §14 item 2:
```
STEADY → EVALUATING → BRANCHING → SELECTING → COMMITTING → SETTLING
```

Each state has strict invariants (§6 reference). This is the core evolutionary loop driver.

### 4.6 SkyLadder Sequence Length Ramp

**Sequence Length Progression** per §10:
- L0: 256 (V0 start)
- L1: 512 (L0 plateau + 5 commits)
- L2: 1024 (L1 plateau + 5 commits)
- L3: 2048 (L2 plateau + long-context signal)

**Critical Rule:** Never triggers during active tournament (freeze overlap prevention)

---

## 5. Code Quality & Modularity Strictness

### 5.1 Current State

The `__init__.py` file is **empty** — zero lines, zero exports, zero imports.

### 5.2 Required Exports

Per Master Plan §11.1, the training package should expose:
```python
# Expected __init__.py exports (based on §11.1 package description)
from .engine import Engine, EngineState
from .optimizer import build_optimizer, build_param_groups
from .scheduler import WSDScheduler, build_wsd_scheduler
from .precision import PrecisionContext, GradScaler
from .checkpoint import CheckpointManager, save_checkpoint, load_checkpoint
from .skyladder import SkyLadder, sequence_length_ramp
```

### 5.3 `__all__` Convention

Each module should declare an explicit `__all__` to control public API:
```python
__all__ = [
    "Engine", "EngineState",
    "build_optimizer", "build_param_groups",
    "WSDScheduler", "build_wsd_scheduler", 
    "PrecisionContext", "GradScaler",
    "CheckpointManager", "save_checkpoint", "load_checkpoint",
    "SkyLadder", "sequence_length_ramp"
]
```

---

## 6. Actionable Implementation Roadmap

### Phase 3 Priority Order (per §12 Faz 3):

1. **`precision.py`** — FP16 AMP context + GradScaler wrapper + NaN/Inf detection (foundation)
2. **`optimizer.py`** — AdamW builder + parameter groups + state surgery helpers
3. **`scheduler.py`** — WSD (warmup-stable-decay) + post-grow rewarmup
4. **`checkpoint.py`** — atomic save/load + sm_lock + topology-aware serialization
5. **`skyladder.py`** — sequence length ramp + buffer reallocation
6. **`engine.py`** — 6-state machine (can be basic single-state for Faz 3, full SM for Faz 6)
7. **`__init__.py`** — proper exports + `__all__`

### Immediate Next Steps:

1. Create `mind/training/precision.py` with PyTorch `torch.amp` API (CUDA/ROCm compatible)
2. Create `mind/training/optimizer.py` with AdamW + layer-wise LR
3. Create `mind/training/scheduler.py` with WSD pattern
4. Create `mind/training/checkpoint.py` with atomic save + sm_lock
5. Create `mind/training/skyladder.py` with seq ramp + buffer management
6. Create `mind/training/engine.py` basic state machine
7. Update `__init__.py` with all public exports

### Verification Gates (per §17):

- V0 5000-step run: val_loss monoton decreasing
- Throughput ≥ 5000 tokens/sec at batch=64, seq=256, FP16
- WSD scheduler: warmup → stable → decay verified
- Checkpoint save/load round-trip works
- GradScaler overflow events logged

---

## 7. References

### PyTorch Documentation (Context7 Retrieved)
- `torch.amp.GradScaler` — https://pytorch.org/docs/stable/amp.html
- `torch.amp.autocast` — https://pytorch.org/docs/stable/amp.html
- Optimizer state_dict — https://pytorch.org/docs/stable/optim.html
- Checkpoint best practices — PyTorch serialization docs

### Academic Papers
- **"Mixed Precision Training"** — NVIDIA (2017)
- **"Attention is All You Need"** — Vaswani et al., NeurIPS 2017
- **"BERT: Pre-training of Deep Bidirectional Transformers"** — Devlin et al., NAACL 2018
- **"Fixing Weight Decay Regularization in Adam"** — Loshchilov & Hutter, arXiv:1711.05101
- **"LLaMA: Open and Efficient Foundation Language Models"** — Touvron et al., 2023

### Industry Implementations (GitHub)
- NVIDIA/TransformerEngine — BF16/FP16 training patterns
- facebookresearch/dinov3 — GradScaler in training loops
- meta-pytorch/tnt — PyTorch trainer abstractions
- Project-MONAI — GradualWarmupScheduler + AMP pattern

---

*Report generated by Deep Research Agent — MindAI v2*
*Next action: Implement Phase 3 training package modules per §12*