"""Corpus abstract base class - random batch sampling (plan §3.6)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import ndarray


class Corpus(ABC):
    """Random-access training corpus contract (plan §3.6).

    Concrete implementations (e.g. MemmapCorpus) stream batches from a
    tokenized memmap store. The same seed must yield a byte-identical batch
    sequence so paired comparisons stay fair (CRN determinism, invariant #3).
    """

    seq_len: int

    @abstractmethod
    def random_batch(self, batch_size: int, rng) -> tuple[ndarray, ndarray]:
        raise NotImplementedError("Corpus.random_batch is a contract stub")

    @abstractmethod
    def set_seq_len(self, n: int) -> None:
        raise NotImplementedError("Corpus.set_seq_len is a contract stub")
