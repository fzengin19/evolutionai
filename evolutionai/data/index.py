"""DataIndex — round-based training-data schedule (plan §3, §6 Faz 1)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from evolutionai.core.errors import IndexError as DataIndexError

SCHEMA_VERSION = 2


class DataIndex:
    """Tracks which corpus rounds have been consumed in the current run.

    A round is a logical chunk of the corpus (e.g. 1B tokens). The index
    supports checkpoint-resume via pickle persistence (schema-versioned,
    so future layout changes don't silently corrupt old state). Round
    indices are 0-based and inclusive on both ends.
    """

    def __init__(self, total_rounds: int, total_tokens: int) -> None:
        if total_rounds < 1:
            raise DataIndexError(f"total_rounds must be >= 1, got {total_rounds}")
        self._total_rounds = total_rounds
        self._total_tokens = total_tokens
        self._completed: set[int] = set()

    @property
    def total_rounds(self) -> int:
        return self._total_rounds

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def completed_rounds(self) -> int:
        return len(self._completed)

    @property
    def is_complete(self) -> bool:
        return len(self._completed) >= self._total_rounds

    @property
    def completed_set(self) -> frozenset[int]:
        return frozenset(self._completed)

    def mark_completed(self, round_idx: int) -> None:
        if not (0 <= round_idx < self._total_rounds):
            raise DataIndexError(f"round_idx {round_idx} out of range [0, {self._total_rounds})")
        if round_idx in self._completed:
            raise DataIndexError(f"round_idx {round_idx} already marked completed")
        self._completed.add(round_idx)

    def for_round(self, round_idx: int, seed: int) -> np.random.Generator:
        """Return a deterministic RNG for round ``round_idx`` seeded with ``seed``.

        Same ``(round_idx, seed)`` → same RNG stream; different rounds
        are independent streams. This is the per-round CRN permutation
        that plan §6 Faz 1 invariant #3 requires: a tournament rerun
        with the same seed reproduces the exact same batch sequence.
        """
        if not (0 <= round_idx < self._total_rounds):
            raise DataIndexError(f"round_idx {round_idx} out of range [0, {self._total_rounds})")

        return np.random.default_rng((round_idx, seed))

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "schema_version": SCHEMA_VERSION,
            "total_rounds": self._total_rounds,
            "total_tokens": self._total_tokens,
            "completed": sorted(self._completed),
        }
        with path.open("wb") as fh:
            pickle.dump(state, fh)

    @classmethod
    def load(cls, path: Path | str) -> DataIndex:
        path = Path(path)
        if not path.exists():
            raise DataIndexError(f"Index file not found: {path}")
        with path.open("rb") as fh:
            state = pickle.load(fh)
        if state.get("schema_version") != SCHEMA_VERSION:
            raise DataIndexError(
                f"DataIndex schema mismatch: file v{state.get('schema_version')}, "
                f"runtime v{SCHEMA_VERSION}"
            )
        idx = cls(total_rounds=state["total_rounds"], total_tokens=state["total_tokens"])
        for r in state["completed"]:
            idx.mark_completed(r)
        return idx


__all__ = ["DataIndex"]
