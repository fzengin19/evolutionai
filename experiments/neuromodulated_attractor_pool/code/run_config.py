import argparse
from dataclasses import dataclass, asdict
from pathlib import Path

@dataclass(frozen=True)
class RunConfig:
    seq_len: int = 512
    dim: int = 256
    layers: int = 4
    heads: int = 8
    ffn_hidden: int = 1024
    pool_dim: int = 128
    batch: int = 16
    micro_batch: int = 4
    steps: int = 1200
    eval_every: int = 300
    val_batches: int = 24
    lr: float = 3e-4
    warmup: int = 100
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    aux_weight: float = 0.05
    attractor_chunk: int = 8
    attractor_gate: float = 0.10
    prefix_fraction: float = 0.5
    tail_noise_prob: float = 0.25
    window_mode: str = "random"
    train_region: int = 1_000_000_000
    train_pool_size: int = 200_000
    val_pool_size: int = 20_000
    k_wta: int = 16
