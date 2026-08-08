"""Per-step training defaults and the three allowed presets (Layer 1; plan §3.9-B).

Only ``cold``, ``warm`` and ``dev`` presets are permitted here. The legacy
preset names are intentionally absent (plan §3.9-B).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    """Per-step training defaults (Layer 1)."""

    batch_size: int = 8
    seq_len: int = 2048
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 200
    total_steps: int = 10000
    amp_dtype: str = "bf16"  # bf16 | fp16 | fp32
    grad_clip: float = 1.0
    schedule_kind: str = "wsd"  # wsd | skyladder
    seed: int = 42
    perf_fast: bool = False


# PRESETS -- ONLY cold, warm, dev. No legacy names (plan §3.9-B).
cold = TrainConfig(
    total_steps=10000,
    warmup_steps=200,
)

warm = TrainConfig(
    total_steps=20000,
    warmup_steps=500,
    lr=2e-4,
)

dev = TrainConfig(
    total_steps=50,  # tiny, sanity-check
    warmup_steps=5,
    batch_size=2,
    seq_len=256,
)
