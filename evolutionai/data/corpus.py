"""Memmap-backed token corpus (plan §3.6, §6 Faz 1)."""

from __future__ import annotations

import contextlib
import mmap
from pathlib import Path

import numpy as np

from evolutionai.core.errors import CorpusError
from evolutionai.core.interfaces.corpus import Corpus

__all__ = ["Corpus", "MemmapCorpus", "ShuffledSinglePassCorpus"]


class MemmapCorpus(Corpus):
    """Read-only uint16-token corpus backed by a numpy memmap.

    Uses POSIX madvise(MADV_RANDOM) to hint the kernel that access
    patterns are random (no readahead benefit). Implements plan §3.6
    Corpus ABC: random_batch yields (input, target) pairs where target
    is the input shifted by one (next-token prediction).
    """

    DTYPE = np.uint16

    def __init__(self, path: Path | str, *, vocab_size: int, dtype: str = "uint16") -> None:
        if dtype != "uint16":
            raise ValueError(f"MemmapCorpus only supports uint16, got {dtype!r}")
        self._path = Path(path)
        if not self._path.exists():
            raise CorpusError(f"Token file not found: {self._path}")
        self.vocab_size = vocab_size
        self.seq_len = 2048
        self.batch_size: int = 1
        self._arr = np.memmap(self._path, dtype=self.DTYPE, mode="r")
        try:
            getattr(self._arr, "_mmap").madvise(mmap.MADV_RANDOM)
        except (AttributeError, OSError):
            pass

    def close(self) -> None:
        """Release the underlying mmap + its file descriptor. Idempotent -- safe to
        call twice or after a partial __init__. The numpy memmap keeps the file handle
        open for the object's lifetime; without an explicit close the fd is only
        released at GC, so long-lived processes that open many corpora leak handles."""
        arr = getattr(self, "_arr", None)
        if arr is not None:
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                with contextlib.suppress(ValueError, OSError, BufferError):
                    mm.close()
            self._arr = None

    def __enter__(self) -> "MemmapCorpus":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def set_seq_len(self, n: int) -> None:
        if n < 2:
            raise ValueError(f"seq_len must be >= 2, got {n}")
        self.seq_len = n

    def set_batch_size(self, n: int) -> None:
        if n < 1:
            raise ValueError(f"batch_size must be >= 1, got {n}")
        self.batch_size = n

    def max_window_start(self) -> int:
        """Largest valid window start index for the current ``seq_len``.

        Raises ``CorpusError`` when the corpus is too small to hold one
        window. Public so a fixed validation stream (plan F0-10) can
        sample and re-materialise windows by index without touching the
        private memmap.
        """
        max_start = len(self._arr) - self.seq_len - 1
        if max_start < 0:
            raise CorpusError(
                f"Corpus too small ({len(self._arr)} tokens) for seq_len={self.seq_len}"
            )
        return int(max_start)

    def batch_from_starts(self, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Materialise ``(input, target)`` for explicit window start indices.

        The deterministic core of ``random_batch``: given the SAME start
        indices it returns byte-identical batches, which is what lets a
        checkpoint persist a validation stream as indices only (plan
        F0-10 -- the checkpoint must not grow with batch size).
        """
        starts = np.asarray(starts, dtype=np.int64)
        max_start = self.max_window_start()
        if starts.size and (starts.min() < 0 or starts.max() > max_start):
            raise CorpusError(
                f"window start out of range [0, {max_start}]: "
                f"[{starts.min()}, {starts.max()}]"
            )
        offsets = np.arange(self.seq_len + 1)
        indices = starts[:, None] + offsets[None, :]
        chunk = np.asarray(self._arr[indices], dtype=np.int64)
        return chunk[:, :-1], chunk[:, 1:]

    def random_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        starts = rng.integers(0, self.max_window_start() + 1, size=batch_size)
        return self.batch_from_starts(starts)


class ShuffledSinglePassCorpus(MemmapCorpus):
    """Globally-shuffled, non-overlapping single-pass corpus.

    Instead of drawing window starts uniformly WITH replacement (which, at a
    budget ~= one epoch, re-sees ~37% of windows and misses ~37%), this tiles
    the corpus into non-overlapping ``seq_len`` windows and visits a random
    PERMUTATION of them -- every window exactly once per pass, full coverage.
    A random per-pass token offset varies the tiling boundaries so a second
    pass is not identical. Because the file is written language-interleaved,
    the global shuffle keeps every batch ~balanced (a raw sequential read
    would swing between languages -- the trap this avoids).

    ``random_batch(batch_size, rng)`` IGNORES ``rng``: the stream is
    deterministic in ``(base_seed, epoch, cursor)``. Resume is byte-exact by
    restoring that triple (``get_sampler_state`` / ``set_sampler_state``);
    the permutation regenerates from ``(base_seed, epoch)`` and the cursor
    fast-forwards -- no replay, no stored permutation.
    """

    def __init__(
        self, path: Path | str, *, vocab_size: int, seed: int = 0, dtype: str = "uint16"
    ) -> None:
        super().__init__(path, vocab_size=vocab_size, dtype=dtype)
        self._base_seed = int(seed)
        self._epoch = 0
        self._cursor = 0
        self._offset = 0
        self._n_windows = 0
        self._perm: np.ndarray | None = None

    def _epoch_rng(self, epoch: int) -> np.random.Generator:
        # Distinct, reproducible stream per (seed, epoch). Passing the list
        # seed directly lets numpy build the SeedSequence internally --
        # byte-identical, and no explicit concrete instantiation for the
        # architecture layering rule to flag.
        return np.random.default_rng([self._base_seed, epoch])

    def _build_epoch(self, epoch: int) -> None:
        g = self._epoch_rng(epoch)
        # Random tiling offset in [0, seq_len) so pass boundaries vary.
        self._offset = int(g.integers(0, self.seq_len)) if self.seq_len > 1 else 0
        n = (len(self._arr) - self._offset - 1) // self.seq_len
        if n < 1:
            raise CorpusError(
                f"Corpus too small ({len(self._arr)} tokens) for one seq_len={self.seq_len} "
                f"window at offset {self._offset}"
            )
        self._n_windows = int(n)
        self._perm = g.permutation(self._n_windows)
        self._epoch = int(epoch)
        self._cursor = 0

    def set_seq_len(self, n: int) -> None:
        # No-op when the seq_len is UNCHANGED and an epoch is already built: rebuilding
        # would reset the cursor to 0, destroying a restored sampler position (the
        # prefetcher re-asserts the same seq_len on every first_batch / worker start).
        if n == self.seq_len and self._perm is not None:
            return
        super().set_seq_len(n)
        # seq_len changed the tiling; rebuild the current epoch's permutation.
        self._build_epoch(self._epoch)

    def n_windows(self) -> int:
        if self._perm is None:
            self._build_epoch(self._epoch)
        return self._n_windows

    def random_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._perm is None:
            self._build_epoch(self._epoch)
        # Collect (offset, window-indices) segments so a batch that crosses an
        # epoch boundary still materialises each window with ITS pass's offset.
        segments: list[tuple[int, np.ndarray]] = []
        need = int(batch_size)
        while need > 0:
            avail = self._n_windows - self._cursor
            take = min(need, avail)
            assert self._perm is not None
            segments.append((self._offset, self._perm[self._cursor : self._cursor + take]))
            self._cursor += take
            need -= take
            if self._cursor >= self._n_windows:
                self._build_epoch(self._epoch + 1)
        starts = np.concatenate(
            [off + win.astype(np.int64) * self.seq_len for off, win in segments]
        )
        return self.batch_from_starts(starts)

    def get_sampler_state(self) -> dict:
        """The (base_seed, epoch, cursor) triple a byte-exact resume needs."""
        return {
            "base_seed": int(self._base_seed),
            "epoch": int(self._epoch),
            "cursor": int(self._cursor),
        }

    def set_sampler_state(self, state: dict) -> None:
        """Restore a checkpointed sampler position. Rebuilds the permutation
        from ``(base_seed, epoch)`` deterministically, then seeks the cursor."""
        self._base_seed = int(state["base_seed"])
        self._build_epoch(int(state["epoch"]))
        cursor = int(state["cursor"])
        if not (0 <= cursor <= self._n_windows):
            raise CorpusError(
                f"sampler cursor {cursor} out of range [0, {self._n_windows}]"
            )
        self._cursor = cursor
