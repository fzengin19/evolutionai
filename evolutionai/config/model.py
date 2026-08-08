"""Network architecture defaults (Layer 1; plan §3.8)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Network architecture defaults. Mirrors core.types.kuark.KuarkConfig."""

    dim: int = 512
    n_heads: int = 8
    head_dim: int = 64
    n_layers: int = 12
    vocab_size: int = 26112
    max_seq_len: int = 2048
    position_kind: str = "rope"
    attention_kind: str = "softmax"
    ffn_kind: str = "swiglu"
    norm_kind: str = "pre_rms"
    cross_kind: str = "none"
    factorized_emb_rank: int = 0  # 0 = tied; >0 = factorized
