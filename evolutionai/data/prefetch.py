"""BatchPrefetcher - async single-element lookahead (plan section 3, section 6 Faz 1)."""

from __future__ import annotations

import copy
import queue
import threading
from types import TracebackType
from typing import Self

import numpy as np

from evolutionai.core.errors import PrefetchError
from evolutionai.core.interfaces.corpus import Corpus

__all__ = ["BatchPrefetcher"]


class BatchPrefetcher:
    """Single-element-lookahead prefetcher for a Corpus.

    A background thread fetches the NEXT batch into a 1-slot queue while
    the trainer consumes the current batch. ``first_batch()`` is sync and
    primes the queue; ``next_batch()`` returns the prefetched batch and
    the worker keeps the queue topped up.

    Lifecycle: use as a context manager (with-statement) or call ``close()``.

    Resume safety: the worker prefetches the NEXT batch (advancing the sampler RNG)
    BEFORE the trainer consumes the current one, so the RNG runs AHEAD of what has
    actually been trained on. A naive snapshot of the live RNG would therefore skip
    the prefetched-but-not-consumed batch on resume. To avoid that, every queued
    batch is tagged with the RNG state AS IT WAS *AFTER* that batch was drawn;
    ``resume_rng_state()`` returns the tag of the LAST CONSUMED batch -- restoring it
    with :meth:`set_rng_state` reproduces the exact next batch, no skip / no repeat.
    """

    def __init__(
        self,
        corpus: Corpus,
        *,
        batch_size: int,
        seq_len: int,
        rng_seed: int = 0,
    ) -> None:
        self._corpus = corpus
        self._batch_size = batch_size
        self._seq_len = seq_len
        self._rng = np.random.default_rng(rng_seed)
        # Queue carries (batch, rng_state, corpus_state) captured AFTER the draw, so
        # the consumer tracks a resume point reflecting only CONSUMED batches, not
        # prefetched ones.
        self._queue: queue.Queue[
            tuple[tuple[np.ndarray, np.ndarray], dict, dict | None]
        ] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self._worker_exc: BaseException | None = None
        # State reflecting the last CONSUMED batch (None before the first consume).
        # The RNG covers rng-driven corpora (MemmapCorpus); the corpus sampler state
        # covers cursor-driven corpora (ShuffledSinglePassCorpus, whose random_batch
        # IGNORES the rng -- its consumed position lives in the corpus cursor, not the
        # numpy RNG, so restoring only the RNG would resume from the wrong window).
        self._resume_rng_state: dict | None = None
        self._resume_corpus_state: dict | None = None

    def _corpus_sampler_state(self) -> dict | None:
        getter = getattr(self._corpus, "get_sampler_state", None)
        return copy.deepcopy(getter()) if callable(getter) else None

    def _draw(self) -> tuple[tuple[np.ndarray, np.ndarray], dict, dict | None]:
        """Draw one batch and capture BOTH the RNG state and the corpus sampler state
        IMMEDIATELY AFTER the draw (the resume point that reproduces the NEXT batch)."""
        batch = self._corpus.random_batch(self._batch_size, self._rng)
        return (batch, copy.deepcopy(self._rng.bit_generator.state),
                self._corpus_sampler_state())

    def resume_rng_state(self) -> dict | None:
        """RNG state reflecting only CONSUMED batches (safe to snapshot for resume).
        ``None`` before any batch has been consumed."""
        return None if self._resume_rng_state is None else copy.deepcopy(
            self._resume_rng_state
        )

    def resume_corpus_state(self) -> dict | None:
        """Corpus sampler state (e.g. ShuffledSinglePassCorpus (base_seed, epoch,
        cursor)) reflecting only CONSUMED batches. ``None`` if the corpus has no
        sampler state or nothing has been consumed yet."""
        return None if self._resume_corpus_state is None else copy.deepcopy(
            self._resume_corpus_state
        )

    def set_rng_state(self, state: dict) -> None:
        """Restore the sampler RNG (from :meth:`resume_rng_state`). Must be called
        before the first ``first_batch``/``next_batch`` on a fresh prefetcher so the
        next draw reproduces the batch that would have followed the last consumed
        one."""
        self._rng.bit_generator.state = copy.deepcopy(state)

    def set_corpus_state(self, state: dict) -> None:
        """Restore the corpus sampler position (from :meth:`resume_corpus_state`) via
        the corpus's ``set_sampler_state``. Call before the first draw on a fresh
        prefetcher so a cursor-driven corpus continues from the last consumed batch.
        The prefetcher's seq_len is asserted FIRST so the restored cursor is
        interpreted against the SAME tiling the reference run used."""
        setter = getattr(self._corpus, "set_sampler_state", None)
        if not callable(setter):
            raise PrefetchError(
                "corpus has no set_sampler_state; cannot restore corpus sampler state"
            )
        self._corpus.set_seq_len(self._seq_len)   # tiling must match before seeking
        setter(copy.deepcopy(state))

    def _record_consumed(self, rng_state: dict, corpus_state: dict | None) -> None:
        self._resume_rng_state = rng_state
        self._resume_corpus_state = corpus_state

    def first_batch(self) -> tuple[np.ndarray, np.ndarray]:
        self._corpus.set_seq_len(self._seq_len)
        batch, rng_after, corpus_after = self._draw()
        self._record_consumed(rng_after, corpus_after)   # batch 0 consumed by return
        if not self._started:
            self._start_worker()
        return batch

    def next_batch(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._started:
            self._start_worker()
        try:
            batch, rng_after, corpus_after = self._queue.get(timeout=30.0)
        except queue.Empty as exc:
            if self._worker_exc is not None:
                raise PrefetchError("BatchPrefetcher worker failed") from self._worker_exc
            raise PrefetchError("BatchPrefetcher worker timed out") from exc
        self._record_consumed(rng_after, corpus_after)   # advance on CONSUME only
        return batch

    def _start_worker(self) -> None:
        self._corpus.set_seq_len(self._seq_len)
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="BatchPrefetcher"
        )
        self._thread.start()
        self._started = True

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                tagged = self._draw()   # (batch, rng_state_after_draw)
            except Exception as exc:
                self._worker_exc = exc
                return
            while not self._stop_event.is_set():
                try:
                    self._queue.put(tagged, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._started = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
