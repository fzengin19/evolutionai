"""Tokenized data preparation (Layer 1; plan §3.8)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DataPrepPreset:
    """Tokenized data preparation (Layer 1)."""

    seq_len: int = 2048
    seed: int = 42
    # Tokenizer-related defaults; matches the multrenizer vocabulary shipped under
    # data/tokenizer_assets (Layer 1 — no _archive imports; see plan §5.0).
    vocab_size: int = 26112
    dtype: str = "uint16"
