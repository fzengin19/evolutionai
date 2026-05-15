"""Faz 11 — engine wires season_mix when train_bucket_corpora is provided."""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from mind.training.engine import _draw_train_batch


class _StubCorpus:
    """Records every random_batch call so we can assert sampling distribution."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: int = 0

    def random_batch(self, batch_size: int, rng: np.random.Generator):
        self.calls += 1
        x = np.zeros((batch_size, 8), dtype=np.int64)
        y = np.zeros((batch_size, 8), dtype=np.int64)
        return x, y


def test_draw_train_batch_uses_legacy_single_corpus_when_no_dict():
    rng = np.random.default_rng(0)
    legacy = _StubCorpus("legacy")
    _draw_train_batch(step=0, train_corpus=legacy, train_bucket_corpora=None,
                      batch_size=4, rng=rng)
    assert legacy.calls == 1


def test_draw_train_batch_uses_bucket_when_dict_provided():
    """Phase 1 (step < warmup_end_step=5000): 100% tr_general → tr_dev alias."""
    rng = np.random.default_rng(0)
    tr_dev = _StubCorpus("tr_dev")
    en_dev = _StubCorpus("en_dev")
    legacy = _StubCorpus("legacy")
    bucket = {"tr_dev": tr_dev, "en_dev": en_dev}
    for _ in range(50):
        _draw_train_batch(step=10, train_corpus=legacy, train_bucket_corpora=bucket,
                          batch_size=4, rng=rng)
    # Phase 1 forces tr_dev exclusively; legacy is untouched.
    assert tr_dev.calls == 50
    assert en_dev.calls == 0
    assert legacy.calls == 0


def test_draw_train_batch_bilingual_phase_mixes_tr_and_en():
    """Phase 2 (5000 ≤ step < 30000): 70% tr / 30% en."""
    rng = np.random.default_rng(1)
    tr_dev = _StubCorpus("tr_dev")
    en_dev = _StubCorpus("en_dev")
    bucket = {"tr_dev": tr_dev, "en_dev": en_dev}
    n = 1000
    for _ in range(n):
        _draw_train_batch(step=10_000, train_corpus=_StubCorpus("x"),
                          train_bucket_corpora=bucket, batch_size=4, rng=rng)
    # Expect ≈ 70/30; tolerate ±10% sampling noise.
    assert 600 <= tr_dev.calls <= 800
    assert 200 <= en_dev.calls <= 400


def test_draw_train_batch_with_empty_bucket_dict_falls_back():
    """Empty bucket dict bypasses season_mix and hits the legacy corpus."""
    rng = np.random.default_rng(0)
    legacy = _StubCorpus("legacy")
    _draw_train_batch(step=10, train_corpus=legacy, train_bucket_corpora={},
                      batch_size=4, rng=rng)
    assert legacy.calls == 1


def test_draw_train_batch_unknown_bucket_uses_uniform_fallback():
    """season_mix's uniform-fallback (canonical name missing) hits the only bucket."""
    rng = np.random.default_rng(0)
    weird = _StubCorpus("zzz_unknown_bucket")
    legacy = _StubCorpus("legacy")
    bucket = {"zzz_unknown_bucket": weird}
    _draw_train_batch(step=10, train_corpus=legacy, train_bucket_corpora=bucket,
                      batch_size=4, rng=rng)
    # season_mix falls back to uniform across available buckets → weird gets called.
    assert weird.calls == 1
    assert legacy.calls == 0
