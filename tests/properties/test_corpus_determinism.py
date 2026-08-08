"""Property-based determinism tests for MemmapCorpus (plan §3.6, invariant #3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from evolutionai.data.corpus import MemmapCorpus
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


@pytest.fixture
def shared_bin(tmp_path: Path) -> Path:
    """Non-periodic 2048-token bin so distinct start indices map to distinct windows."""
    path = tmp_path / "shared.bin"
    np.arange(2048, dtype=np.uint16).tofile(path)
    return path


@pytest.mark.properties
@given(
    batch_size=st.integers(min_value=1, max_value=8), seq_len=st.integers(min_value=2, max_value=16)
)
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_same_seed_same_batch(shared_bin: Path, batch_size: int, seq_len: int) -> None:
    a = MemmapCorpus(shared_bin, vocab_size=2048)
    b = MemmapCorpus(shared_bin, vocab_size=2048)
    a.set_seq_len(seq_len)
    b.set_seq_len(seq_len)
    xa, ya = a.random_batch(batch_size, np.random.default_rng(42))
    xb, yb = b.random_batch(batch_size, np.random.default_rng(42))
    np.testing.assert_array_equal(xa, xb)
    np.testing.assert_array_equal(ya, yb)


@pytest.mark.properties
@given(
    batch_size=st.integers(min_value=1, max_value=8), seq_len=st.integers(min_value=2, max_value=16)
)
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_different_seed_different_batch(shared_bin: Path, batch_size: int, seq_len: int) -> None:
    corpus = MemmapCorpus(shared_bin, vocab_size=2048)
    corpus.set_seq_len(seq_len)
    rng_a = np.random.default_rng(42)
    rng_b = np.random.default_rng(7)
    xa0, _ = corpus.random_batch(batch_size, rng_a)
    xb0, _ = corpus.random_batch(batch_size, rng_b)
    xa1, _ = corpus.random_batch(batch_size, rng_a)
    xb1, _ = corpus.random_batch(batch_size, rng_b)
    same = np.array_equal(xa0, xb0) and np.array_equal(xa1, xb1)
    assert not same


@pytest.mark.properties
@given(
    batch_size=st.integers(min_value=1, max_value=8), seq_len=st.integers(min_value=2, max_value=16)
)
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_batch_tokens_within_vocab(shared_bin: Path, batch_size: int, seq_len: int) -> None:
    vocab = 2048
    corpus = MemmapCorpus(shared_bin, vocab_size=vocab)
    corpus.set_seq_len(seq_len)
    x, y = corpus.random_batch(batch_size, np.random.default_rng(42))
    assert int(x.max()) < vocab
    assert int(y.max()) < vocab


@pytest.mark.properties
@given(
    batch_size=st.integers(min_value=1, max_value=8), seq_len=st.integers(min_value=2, max_value=16)
)
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_targets_are_shifted_inputs(shared_bin: Path, batch_size: int, seq_len: int) -> None:
    corpus = MemmapCorpus(shared_bin, vocab_size=2048)
    corpus.set_seq_len(seq_len)
    x, y = corpus.random_batch(batch_size, np.random.default_rng(42))
    np.testing.assert_array_equal(y[:, :-1], x[:, 1:])
