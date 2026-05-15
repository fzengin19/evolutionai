"""Faz 2b unit tests — MemmapCorpus reader on synthetic uint16 data.

We don't depend on the real `data/tokenized/*.bin` here; instead each test
writes its own tiny binary into a tmp path. This keeps tests fast and
hermetic (no network, no HF datasets cache).
"""
from __future__ import annotations

import numpy as np
import pytest

from mind.data.corpus import (
    DTYPE,
    MemmapCorpus,
    corpus_info,
    discover_corpora,
    load_memmap,
)


def _write_synth(path, n_tokens, vocab_max=26112):
    """Write `n_tokens` random uint16 tokens to `path`."""
    rng = np.random.default_rng(seed=0)
    arr = rng.integers(0, vocab_max, size=n_tokens, dtype=DTYPE)
    arr.tofile(path)


def test_load_memmap_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_memmap(tmp_path / "nope.bin")


def test_load_memmap_empty_file_raises(tmp_path):
    p = tmp_path / "empty.bin"
    p.touch()
    with pytest.raises(ValueError, match="empty"):
        load_memmap(p)


def test_corpus_info_reports_tokens_and_mb(tmp_path):
    p = tmp_path / "x.bin"
    _write_synth(p, 100_000)
    info = corpus_info(p)
    assert info.n_tokens == 100_000
    assert info.size_mb == pytest.approx(100_000 * 2 / (1024 * 1024), rel=1e-6)


def test_memmap_corpus_window_returns_shifted_pair(tmp_path):
    p = tmp_path / "x.bin"
    _write_synth(p, 1024)
    c = MemmapCorpus(p, seq_len=128)
    inputs, targets = c.window(0)
    assert inputs.shape == (128,)
    assert targets.shape == (128,)
    assert inputs.dtype == np.int64
    # targets are inputs shifted by one
    raw = load_memmap(p)
    np.testing.assert_array_equal(inputs, raw[0:128].astype(np.int64))
    np.testing.assert_array_equal(targets, raw[1:129].astype(np.int64))


def test_memmap_corpus_random_batch_shape_and_validity(tmp_path):
    p = tmp_path / "x.bin"
    _write_synth(p, 50_000)
    c = MemmapCorpus(p, seq_len=256)
    bi, bt = c.random_batch(batch_size=8, rng=np.random.default_rng(42))
    assert bi.shape == (8, 256)
    assert bt.shape == (8, 256)
    assert bi.dtype == np.int64 and bt.dtype == np.int64
    # All targets are >= 0 (valid token ids), < uint16 max
    assert (bi >= 0).all() and (bt >= 0).all()
    assert (bi < 26112).all() and (bt < 26112).all()


def test_memmap_corpus_too_small_raises(tmp_path):
    p = tmp_path / "x.bin"
    _write_synth(p, 64)
    with pytest.raises(ValueError, match="only"):
        MemmapCorpus(p, seq_len=128)


def test_memmap_corpus_seq_len_one_rejected(tmp_path):
    p = tmp_path / "x.bin"
    _write_synth(p, 1024)
    with pytest.raises(ValueError, match="seq_len"):
        MemmapCorpus(p, seq_len=1)


def test_discover_corpora_lists_bin_files(tmp_path):
    _write_synth(tmp_path / "a.bin", 1000)
    _write_synth(tmp_path / "b.bin", 2000)
    (tmp_path / "notes.txt").write_text("ignore me")
    found = discover_corpora(tmp_path)
    assert set(found.keys()) == {"a", "b"}
    assert found["a"].n_tokens == 1000
    assert found["b"].n_tokens == 2000


def test_discover_corpora_returns_empty_for_missing_dir(tmp_path):
    assert discover_corpora(tmp_path / "does_not_exist") == {}
