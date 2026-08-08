"""Evaluator abstract base class - CRN-deterministic validation loss (plan §3.6)."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Evaluator(ABC):
    """CRN-deterministic validation loss contract (plan §3.6).

    The evaluation batches come from the same controlled-random-number stream
    as training so paired comparisons stay fair (invariant #3). Returns a
    single scalar validation loss.
    """

    @abstractmethod
    def evaluate(self, net: Network, corpus: Corpus, *, steps: int) -> float:
        raise NotImplementedError("Evaluator.evaluate is a contract stub")
