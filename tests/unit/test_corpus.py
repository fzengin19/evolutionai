"""Unit tests for MemmapCorpus (plan §3.6, §6 Faz 1; invariants #3, #9)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from evolutionai.core.errors import CorpusError
from evolutionai.core.interfaces.corpus import Corpus
from evolutionai.data.corpus import MemmapCorpus


@pytest.fixture
def tiny_bin(tmp_path: Path) -> Path:
    """1024-token uint16 bin; values kept in [0, 256) for bounded-vocab checks."""
    path = tmp_path / "data.bin"
    (np.arange(1024, dtype=np.uint16) % 256).tofile(path)
    return path


@pytest.mark.unit
def test_seq_len_class_attribute(tiny_bin: Path) -> None:
    corpus = MemmapCorpus(tiny_bin, vocab_size=256)
    assert corpus.seq_len == 2048


@pytest.mark.unit
def test_set_seq_len_updates_attribute(tiny_bin: Path) -> None:
    corpus = MemmapCorpus(tiny_bin, vocab_size=256)
    corpus.set_seq_len(32)
    assert corpus.seq_len == 32


@pytest.mark.unit
def test_random_batch_shapes(tiny_bin: Path) -> None:
    corpus = MemmapCorpus(tiny_bin, vocab_size=256)
    corpus.set_seq_len(8)
    x, y = corpus.random_batch(4, np.random.default_rng(42))
    assert x.shape == (4, 8)
    assert y.shape == (4, 8)


@pytest.mark.unit
def test_random_batch_dtype(tiny_bin: Path) -> None:
    corpus = MemmapCorpus(tiny_bin, vocab_size=256)
    corpus.set_seq_len(8)
    x, y = corpus.random_batch(4, np.random.default_rng(42))
    assert x.dtype == np.int64
    assert y.dtype == np.int64


@pytest.mark.unit
def test_random_batch_within_bounds(tiny_bin: Path) -> None:
    vocab = 256
    corpus = MemmapCorpus(tiny_bin, vocab_size=vocab)
    corpus.set_seq_len(8)
    x, y = corpus.random_batch(8, np.random.default_rng(42))
    assert int(x.max()) < vocab
    assert int(y.max()) < vocab
    assert int(x.min()) >= 0
    assert int(y.min()) >= 0


@pytest.mark.unit
def test_random_batch_targets_are_shifted(tiny_bin: Path) -> None:
    corpus = MemmapCorpus(tiny_bin, vocab_size=256)
    corpus.set_seq_len(8)
    x, y = corpus.random_batch(4, np.random.default_rng(42))
    np.testing.assert_array_equal(y[:, :-1], x[:, 1:])


@pytest.mark.unit
def test_set_seq_len_after_construction(tiny_bin: Path) -> None:
    corpus = MemmapCorpus(tiny_bin, vocab_size=256)
    corpus.set_seq_len(16)
    x, _ = corpus.random_batch(2, np.random.default_rng(42))
    assert x.shape == (2, 16)


@pytest.mark.unit
def test_concrete_via_abc_type_check(tiny_bin: Path) -> None:
    corpus = MemmapCorpus(tiny_bin, vocab_size=256)
    assert isinstance(corpus, Corpus)


@pytest.mark.unit
def test_invalid_dtype_raises(tiny_bin: Path) -> None:
    with pytest.raises(ValueError):
        MemmapCorpus(tiny_bin, vocab_size=256, dtype="float32")


@pytest.mark.unit
def test_madvise_faultless(tiny_bin: Path) -> None:
    corpus = MemmapCorpus(tiny_bin, vocab_size=256)
    assert corpus.seq_len == 2048


@pytest.mark.unit
def test_missing_file_raises_corpus_error(tmp_path: Path) -> None:
    with pytest.raises(CorpusError):
        MemmapCorpus(tmp_path / "nope.bin", vocab_size=256)


@pytest.mark.unit
def test_batch_size_class_default_is_one(tiny_bin: Path) -> None:
    """Plan §B1: ``MemmapCorpus`` carries an explicit ``batch_size`` state
    so ``apply_batch_plan`` can mutate it at runtime. The constructor
    default must remain ``1`` to preserve back-compat with existing
    callers that never read ``corpus.batch_size`` (e.g. dev fixtures,
    hand-rolled harnesses). The real batch is still selected by
    ``scripts/train.py`` / ``scripts/grow.py`` through
    ``set_batch_size`` / direct assignment."""

    corpus = MemmapCorpus(tiny_bin, vocab_size=256)

    assert corpus.batch_size == 1


@pytest.mark.unit
def test_set_batch_size_updates_attribute(tiny_bin: Path) -> None:
    corpus = MemmapCorpus(tiny_bin, vocab_size=256)

    corpus.set_batch_size(8)

    assert corpus.batch_size == 8


@pytest.mark.unit
def test_set_batch_size_is_runtime_settable(tiny_bin: Path) -> None:
    """Plan §B1: ``apply_batch_plan`` mutates ``batch_size`` at runtime,
    after the corpus has been constructed. Pin the runtime mutation
    contract: setter must work repeatedly and accumulate the latest
    value."""

    corpus = MemmapCorpus(tiny_bin, vocab_size=256)

    corpus.set_batch_size(4)
    assert corpus.batch_size == 4
    corpus.set_batch_size(16)
    assert corpus.batch_size == 16
    corpus.set_batch_size(2)
    assert corpus.batch_size == 2


@pytest.mark.unit
@pytest.mark.parametrize("invalid", [0, -1, -1024])
def test_set_batch_size_rejects_non_positive(tiny_bin: Path, invalid: int) -> None:
    """Plan §B1 invariant: ``batch_size`` is the per-call micro-batch
    count that feeds ``TrainLoop._batch_iter``. A zero or negative value
    would silently produce empty batches. Reject eagerly at the setter
    so callers fail at the policy boundary, not deep inside the loop."""

    corpus = MemmapCorpus(tiny_bin, vocab_size=256)

    with pytest.raises(ValueError):
        corpus.set_batch_size(invalid)


@pytest.mark.unit
def test_close_releases_mmap_and_is_idempotent(tiny_bin: Path) -> None:
    """Audit fix-forward (task 2): close() must release the underlying mmap + its file
    descriptor, not wait for GC. Idempotent."""
    corpus = MemmapCorpus(tiny_bin, vocab_size=256)
    mm = corpus._arr._mmap                      # the mmap owning the fd
    assert not mm.closed
    corpus.close()
    assert mm.closed, "close() must release the mmap (and its file descriptor)"
    corpus.close()                              # idempotent -- no raise


@pytest.mark.unit
def test_context_manager_closes_on_exit(tiny_bin: Path) -> None:
    with MemmapCorpus(tiny_bin, vocab_size=256) as corpus:
        mm = corpus._arr._mmap
        assert not mm.closed
    assert mm.closed, "__exit__ must close the mmap"
