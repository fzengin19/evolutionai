"""Kuark configuration value-object (axis kinds + layout spec)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class AxisKind(StrEnum):
    """Five model axes (plan §1). String-valued for serialisation safety."""

    POSITION = "position"
    ATTENTION = "attention"
    FFN = "ffn"
    NORM = "norm"
    CROSS = "cross"


@dataclass(frozen=True)
class KuarkConfig:
    """Default Kuark layout spec used to build networks.

    The base spec covers rope + softmax + swiglu + pre_rms + none-cross.
    Each axis carries a kind tag and an opaque params dict for axis-specific knobs.
    """

    position_kind: AxisKind = AxisKind.POSITION
    attention_kind: AxisKind = AxisKind.ATTENTION
    ffn_kind: AxisKind = AxisKind.FFN
    norm_kind: AxisKind = AxisKind.NORM
    cross_kind: AxisKind = AxisKind.CROSS
    n_layers: int = 12
    dim: int = 512
    n_heads: int = 8
    head_dim: int = 64
    ffn_hidden_dim: int = 2048
    # FFN width multiplier: hidden_dim = ffn_mult * dim. Default 4 keeps
    # the pre-existing Block behaviour (4*dim). The Genesis hybrid base
    # uses 2 (the archive 33M convention) to trim FFN params.
    ffn_mult: int = 4
    vocab_size: int = 26112
    max_seq_len: int = 2048
    qk_norm: bool = False
    # FactorizedEmbedding rank. 0 = tied nn.Embedding (default);
    # >0 = ALBERT-style vocab->rank->dim factorisation with a separate
    # output head (keeps the 26k-vocab table from dominating a small model).
    factorized_emb_rank: int = 0
    params: dict[str, str | int | float | bool] = field(default_factory=dict)
