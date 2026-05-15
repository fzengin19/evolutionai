"""Memmap-backed token corpus reader.

Storage format: one flat binary file per bucket (e.g. `tr_dev.bin`, `en_dev.bin`),
dtype = uint16 (vocab ≤ 65,535 so each token is 2 bytes). Documents are
concatenated; an EOS token (id=2 for `</s>`) separates them.

This module is read-only — the writer lives in `scripts/prepare_data.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


# Master plan §8.3: vocab=26,112 → fits in uint16 (max 65,535).
DTYPE = np.uint16
DTYPE_NBYTES = 2


@dataclass(frozen=True)
class CorpusInfo:
    path: Path
    n_tokens: int
    size_mb: float


def load_memmap(path: Path | str) -> np.ndarray:
    """Load a tokenized binary as a memmap uint16 array (lazy, no full read)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Corpus binary missing: {p}")
    if p.stat().st_size == 0:
        raise ValueError(f"Corpus binary is empty: {p}")
    return np.memmap(str(p), dtype=DTYPE, mode="r")


def corpus_info(path: Path | str) -> CorpusInfo:
    p = Path(path)
    size_bytes = p.stat().st_size
    return CorpusInfo(
        path=p,
        n_tokens=size_bytes // DTYPE_NBYTES,
        size_mb=size_bytes / (1024 * 1024),
    )


class MemmapCorpus:
    """Random-access window sampler over a tokenized memmap.

    A "window" is `seq_len + 1` consecutive tokens — the first `seq_len`
    become inputs, the trailing `seq_len` become next-token targets. The
    valid number of distinct starting positions is `len(tokens) - seq_len - 1`.
    """

    def __init__(self, path: Path | str, seq_len: int) -> None:
        if seq_len < 2:
            raise ValueError(f"seq_len must be ≥ 2, got {seq_len}")
        self.path = Path(path)
        self.seq_len = seq_len
        self.tokens = load_memmap(self.path)
        self.n_valid_starts = max(0, len(self.tokens) - seq_len - 1)
        if self.n_valid_starts == 0:
            raise ValueError(
                f"Corpus at {self.path} has only {len(self.tokens)} tokens — "
                f"need at least {seq_len + 1} for one window."
            )

    def __len__(self) -> int:
        return self.n_valid_starts

    def window(self, start: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (inputs, targets) starting at token index `start`. int64."""
        if start < 0 or start > self.n_valid_starts:
            raise IndexError(f"start={start} outside [0, {self.n_valid_starts}]")
        chunk = self.tokens[start:start + self.seq_len + 1].astype(np.int64)
        return chunk[:-1], chunk[1:]

    def random_batch(
        self, batch_size: int, rng: np.random.Generator | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample `batch_size` random windows. Returns (inputs, targets) int64.

        Implementation: vectorized fancy-indexing into the memmap (one call,
        no Python loop). For b=64, s=256 this collects 32 KB of uint16 per
        batch — page-cache resident after the first epoch, so essentially
        free vs. the per-step Python-loop variant.
        """
        rng = rng or np.random.default_rng()
        starts = rng.integers(0, self.n_valid_starts + 1, size=batch_size)
        # Broadcast: (batch_size, 1) + (1, seq_len+1) → (batch_size, seq_len+1)
        offsets = np.arange(self.seq_len + 1, dtype=np.int64)
        indices = starts.astype(np.int64)[:, None] + offsets[None, :]
        chunk = np.asarray(self.tokens[indices], dtype=np.int64)
        return chunk[:, :-1], chunk[:, 1:]

    def summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "n_tokens": int(len(self.tokens)),
            "size_mb": self.path.stat().st_size / (1024 * 1024),
            "seq_len": self.seq_len,
            "n_valid_starts": self.n_valid_starts,
            "dtype": str(DTYPE),
        }


def discover_corpora(data_dir: Path | str) -> dict[str, CorpusInfo]:
    """Return {bucket_name: CorpusInfo} for every *.bin under `data_dir`."""
    out: dict[str, CorpusInfo] = {}
    root = Path(data_dir)
    if not root.exists():
        return out
    for p in sorted(root.glob("*.bin")):
        bucket = p.stem  # e.g. "tr_dev"
        out[bucket] = corpus_info(p)
    return out
