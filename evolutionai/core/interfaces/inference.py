"""Inference contracts (Faz 12 Block A, faz11-12 plan §4 item 3).

``TextGenerator`` is the sampling contract the serving layer talks to;
``SamplingSpec`` is the frozen value object carrying the sampling
policy. The defaults ARE the product policy (buttons-only UI: no
sampling knobs are exposed to the operator); callers that need a
different policy construct a new spec explicitly in code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class SamplingSpec:
    """Immutable sampling policy.

    ``temperature <= 0`` selects greedy decoding. ``top_k = 0`` and
    ``top_p = 1.0`` disable their respective filters;
    ``no_repeat_ngram = 0`` disables the hard n-gram ban and
    ``repetition_penalty = 1.0`` disables the soft repetition penalty.
    ``seed`` makes stochastic decoding reproducible.

    The two repetition controls are complementary: ``no_repeat_ngram``
    hard-bans an exact n-gram from recurring, while
    ``repetition_penalty`` (Keskar et al. 2019) softly down-weights any
    already-seen token. Small / early models over-repeat frequent tokens
    that never form an exact banned n-gram, so both are on by default
    (ngram 3, penalty 1.15 per Gemma-3's inference recipe).
    """

    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 0
    top_p: float = 0.95
    no_repeat_ngram: int = 3
    repetition_penalty: float = 1.15
    seed: int = 0

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError(
                f"max_new_tokens must be >= 1, got {self.max_new_tokens}"
            )
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.no_repeat_ngram < 0:
            raise ValueError(
                f"no_repeat_ngram must be >= 0, got {self.no_repeat_ngram}"
            )
        if self.repetition_penalty < 1.0:
            raise ValueError(
                f"repetition_penalty must be >= 1.0 (1.0 = off), "
                f"got {self.repetition_penalty}"
            )


class TextGenerator(ABC):
    """Autoregressive token generation over a prompt."""

    @abstractmethod
    def generate(
        self,
        prompt_ids: Sequence[int],
        *,
        spec: SamplingSpec | None = None,
    ) -> list[int]:
        """Return ONLY the newly generated token ids (prompt excluded)."""
