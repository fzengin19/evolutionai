"""Shared CRN (Common Random Numbers) batch source for the tournament.

Within one rung every candidate MUST see the same batches in the
same order from the same seed (so the per-candidate drop is
measured against a like-for-like baseline and not against
batch-induced noise). Across rungs the batches may differ (a new
rung may want a longer window for a tighter measurement).

The ``SharedCRNSource`` does NOT draw batches from the live
corpus -- the corpus cursor is owned by the train loop's sampler
and the tournament's CRN measurement must NOT perturb it
(otherwise the live run's data shuffle would change under
probing). Instead the CRN source materialises a small
pre-computed batch list ONCE per rung from a seeded local RNG:

    >>> src = SharedCRNSource(seed=42, batch_size=4, seq_len=8, n_batches=10)
    >>> xs, ys = src.batch_at(step)  # deterministic; same step -> same tensors

The tensors are torch.long on the device the caller requests, so
they can be fed directly to the probe runner. The CRN source
keeps the materialised tensors alive for the lifetime of the
rung (the memory cost is bounded by ``batch_size * seq_len *
n_batches * dtype`` and is small at the test scale).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class SharedCRNSource:
    """Deterministic, pre-materialised batch source for one rung.

    The default ``vocab_size=64`` matches the small e2e tests so
    the test network's ``embed(V=64)`` produces no out-of-range
    indices. Production callers override with the real
    ``spec.vocab_size`` (e.g. 26112).
    """

    seed: int = 0
    batch_size: int = 4
    seq_len: int = 8
    n_batches: int = 1
    vocab_size: int = 64
    _batches: list[tuple[np.ndarray, np.ndarray]] | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {self.seq_len}")
        if self.vocab_size < 2:
            raise ValueError(f"vocab_size must be >= 2, got {self.vocab_size}")
        if self.n_batches < 1:
            raise ValueError(f"n_batches must be >= 1, got {self.n_batches}")
        if self._batches is None:
            rng = np.random.default_rng(int(self.seed))
            self._batches = []
            for _ in range(int(self.n_batches)):
                x = rng.integers(
                    0,
                    int(self.vocab_size),
                    size=(int(self.batch_size), int(self.seq_len)),
                )
                # Targets = next-token shift; the test does not require real content.
                y = rng.integers(
                    0,
                    int(self.vocab_size),
                    size=(int(self.batch_size), int(self.seq_len)),
                )
                self._batches.append((x, y))

    @classmethod
    def from_corpus(
        cls,
        corpus: Any,
        *,
        seed: int,
        n_batches: int,
        batch_size: int | None = None,
    ) -> "SharedCRNSource":
        """Materialise a rung stream from the already-wired corpus.

        The source uses a private NumPy generator, so creating the CRN
        stream does not advance the TrainLoop sampler. The resulting arrays
        are owned by the source and are reused by every candidate in the
        rung.
        """
        if n_batches < 1:
            raise ValueError(f"n_batches must be >= 1, got {n_batches}")
        size = int(batch_size if batch_size is not None else corpus.batch_size)
        seq_len = int(getattr(corpus, "seq_len", 2))
        vocab_size = int(getattr(corpus, "vocab_size", 64))
        source = cls(
            seed=int(seed),
            batch_size=size,
            seq_len=seq_len,
            n_batches=1,
            vocab_size=vocab_size,
        )
        rng = np.random.default_rng(int(seed))
        batches: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(int(n_batches)):
            x, y = corpus.random_batch(size, rng)
            batches.append((np.asarray(x).copy(), np.asarray(y).copy()))
        source._batches = batches
        source.n_batches = int(n_batches)
        return source

    @classmethod
    def from_batches(
        cls,
        batches: list[tuple[Any, Any]],
        *,
        seed: int = 0,
    ) -> "SharedCRNSource":
        """Build a source from pre-existing CPU batches for compatibility."""
        if not batches:
            raise ValueError("batches must not be empty")
        first_x, _ = batches[0]
        first_x = np.asarray(first_x)
        source = cls(
            seed=int(seed),
            batch_size=int(first_x.shape[0]),
            seq_len=int(first_x.shape[1]),
            n_batches=1,
            vocab_size=max(2, int(np.max(first_x)) + 1),
        )
        source._batches = [
            (np.asarray(x).copy(), np.asarray(y).copy()) for x, y in batches
        ]
        source.n_batches = len(source._batches)
        return source

    def __len__(self) -> int:
        assert self._batches is not None
        return len(self._batches)

    def numpy_batch_at(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        """Return an owned CPU batch for the shared TrainLoop adapter."""
        if self._batches is None or not self._batches:
            raise RuntimeError("SharedCRNSource has no batches")
        idx = int(step) % len(self._batches)
        x, y = self._batches[idx]
        return x, y

    def batch_at(self, step: int, *, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """Return the ``step``-th batch as a (x, y) pair of long tensors on ``device``.

        ``step`` is clamped into ``[0, len(self))`` so an out-of-range
        index never raises -- the probe runner can safely ask for
        ``step=0`` repeatedly (the rung-fixed baseline is at step 0)
        without fearing an IndexError.
        """
        if self._batches is None or not self._batches:
            raise RuntimeError("SharedCRNSource has no batches")
        idx = int(step) % len(self._batches)
        x_np, y_np = self._batches[idx]
        device = torch.device(device) if not isinstance(device, torch.device) else device
        x = torch.as_tensor(np.asarray(x_np), dtype=torch.long, device=device)
        y = torch.as_tensor(np.asarray(y_np), dtype=torch.long, device=device)
        return x, y


@dataclass
class CRNCorpusAdapter:
    """Corpus facade that feeds one shared source to a TrainLoop."""

    source: SharedCRNSource
    cursor: int = 0

    @property
    def batch_size(self) -> int:
        return int(self.source.batch_size)

    @property
    def seq_len(self) -> int:
        return int(self.source.seq_len)

    @property
    def vocab_size(self) -> int:
        return int(self.source.vocab_size)

    def set_seq_len(self, n: int) -> None:
        if int(n) != self.seq_len:
            raise ValueError(
                f"CRNCorpusAdapter cannot change seq_len from {self.seq_len} to {n}"
            )

    def random_batch(self, batch_size: int, rng: Any) -> tuple[np.ndarray, np.ndarray]:
        del batch_size, rng
        batch = self.source.numpy_batch_at(self.cursor)
        self.cursor += 1
        return batch


__all__ = ["CRNCorpusAdapter", "SharedCRNSource"]
