"""Tokenizer abstract base class - external system port (plan §3.6, §3.8)."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Tokenizer(ABC):
    """Encode/decode port for an external tokenizer system (plan §3.8).

    Layer 0 treats the tokenizer as a swappable external port; the concrete
    adapter lives in ``data/tokenizer.py`` and wraps the shared multrenizer.
    Turkish may appear only as data passing through ``encode``/``decode``,
    never in code, comments, or names (plan §3.9-B).
    """

    vocab_size: int

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        raise NotImplementedError("Tokenizer.encode is a contract stub")

    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError("Tokenizer.decode is a contract stub")
