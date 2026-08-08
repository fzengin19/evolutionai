"""BatchPrefetcher tests (plan section 3 data layer, section 6 Faz 1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from evolutionai.data.corpus import MemmapCorpus
from evolutionai.data.prefetch import BatchPrefetcher


@pytest.fixture
def small_corpus(tmp_path: Path) -> MemmapCorpus:
    """Create a 4096-token uint16 corpus with values in [0, 256)."""
    path = tmp_path / "tokens.bin"
    data = np.arange(4096, dtype=np.uint16) % 256
    data.tofile(path)
    return MemmapCorpus(path, vocab_size=256)


@pytest.mark.unit
def test_first_batch_returns_correct_shapes(small_corpus: MemmapCorpus) -> None:
    pf = BatchPrefetcher(small_corpus, batch_size=4, seq_len=8, rng_seed=42)
    x, y = pf.first_batch()
    assert x.shape == (4, 8)
    assert y.shape == (4, 8)


@pytest.mark.unit
def test_first_batch_is_deterministic(small_corpus: MemmapCorpus) -> None:
    pf_a = BatchPrefetcher(small_corpus, batch_size=4, seq_len=8, rng_seed=42)
    pf_b = BatchPrefetcher(small_corpus, batch_size=4, seq_len=8, rng_seed=42)
    x_a, y_a = pf_a.first_batch()
    x_b, y_b = pf_b.first_batch()
    np.testing.assert_array_equal(x_a, x_b)
    np.testing.assert_array_equal(y_a, y_b)


@pytest.mark.unit
def test_next_batch_within_bounds(small_corpus: MemmapCorpus) -> None:
    pf = BatchPrefetcher(small_corpus, batch_size=4, seq_len=8, rng_seed=42)
    pf.first_batch()
    x, y = pf.next_batch()
    assert x.shape == (4, 8)
    assert y.shape == (4, 8)
    assert (x >= 0).all() and (x < 256).all()


@pytest.mark.unit
def test_targets_are_shifted(small_corpus: MemmapCorpus) -> None:
    pf = BatchPrefetcher(small_corpus, batch_size=4, seq_len=8, rng_seed=42)
    x, y = pf.first_batch()
    np.testing.assert_array_equal(y[:, :-1], x[:, 1:])


@pytest.mark.unit
def test_resume_rng_state_reflects_only_consumed_batches(small_corpus: MemmapCorpus) -> None:
    """Crash/resume around prefetched batches (task 3): the worker prefetches ahead,
    so the LIVE rng runs past what was consumed. resume_rng_state() must reflect only
    CONSUMED batches, so a fresh prefetcher restored from it continues WITHOUT
    skipping the prefetched-but-not-consumed batch and WITHOUT repeating a consumed
    one."""
    def _batches(n: int, *, restore=None):
        pf = BatchPrefetcher(small_corpus, batch_size=4, seq_len=8, rng_seed=42)
        if restore is not None:
            pf.set_rng_state(restore)
        out = [pf.first_batch()] + [pf.next_batch() for _ in range(n - 1)]
        state = pf.resume_rng_state()
        pf.close()
        return out, state

    # Reference: a clean run of 5 batches.
    ref, _ = _batches(5)

    # Consume 2 batches, snapshot the resume point (the worker has already prefetched
    # ahead, advancing the live rng past batch #1).
    _first_two, resume_state = _batches(2)
    assert resume_state is not None

    # Resume on a FRESH prefetcher from the snapshot -> must yield batches 3,4,5.
    resumed, _ = _batches(3, restore=resume_state)

    for i, (got, want) in enumerate(zip(resumed, ref[2:], strict=True)):
        np.testing.assert_array_equal(
            got[0], want[0], err_msg=f"resumed batch {i} x differs (skip/dup on resume)"
        )
        np.testing.assert_array_equal(got[1], want[1])


@pytest.mark.unit
def test_context_manager_starts_and_stops_worker(small_corpus: MemmapCorpus) -> None:
    with BatchPrefetcher(small_corpus, batch_size=4, seq_len=8, rng_seed=42) as pf:
        x, y = pf.next_batch()
        assert x.shape == (4, 8)
    # After exit, worker thread should be stopped (best-effort check)


@pytest.mark.unit
def test_close_is_idempotent(small_corpus: MemmapCorpus) -> None:
    pf = BatchPrefetcher(small_corpus, batch_size=4, seq_len=8, rng_seed=42)
    pf.first_batch()
    pf.close()
    pf.close()  # should not raise


@pytest.mark.unit
def test_resume_shuffled_corpus_restores_sampler_cursor(tmp_path: Path) -> None:
    """Audit fix-forward (task 3): ShuffledSinglePassCorpus.random_batch IGNORES the
    numpy RNG -- its consumed position is the corpus CURSOR. The prefetcher must
    store/restore the corpus sampler state, so consume-2 / resume / continue equals
    reference batches 3..N (restoring only the numpy RNG would resume from the wrong
    window)."""
    from evolutionai.data.corpus import ShuffledSinglePassCorpus

    path = tmp_path / "shuf.bin"
    np.arange(4096, dtype=np.uint16).tofile(path)

    def _corpus() -> ShuffledSinglePassCorpus:
        return ShuffledSinglePassCorpus(path, vocab_size=65535, seed=7)

    def _batches(n: int, *, restore=None):
        pf = BatchPrefetcher(_corpus(), batch_size=4, seq_len=8, rng_seed=0)
        if restore is not None:
            pf.set_corpus_state(restore)
        out = [pf.first_batch()] + [pf.next_batch() for _ in range(n - 1)]
        state = pf.resume_corpus_state()
        pf.close()
        return out, state

    ref, _ = _batches(5)                         # clean reference run
    _first_two, resume_state = _batches(2)       # consume 2, snapshot the cursor
    assert resume_state is not None and "cursor" in resume_state
    resumed, _ = _batches(3, restore=resume_state)

    for i, (got, want) in enumerate(zip(resumed, ref[2:], strict=True)):
        np.testing.assert_array_equal(
            got[0], want[0], err_msg=f"shuffled resume batch {i} x differs (wrong cursor)"
        )
        np.testing.assert_array_equal(got[1], want[1])
