"""SequenceBuckets tests (plan section 3 data layer, section 6 Faz 1)."""

from __future__ import annotations

import pytest
from evolutionai.core.errors import BucketError
from evolutionai.data.buckets import BucketProtocol, SequenceBuckets


@pytest.mark.unit
def test_general_bucket_uniform_weights() -> None:
    """The general bucket is always available with uniform sampling weights."""
    buckets = SequenceBuckets(active=["general"])
    weights = buckets.weights(seq_len=2048, vocab_size=26112)
    assert weights["general"] == 1.0
    assert sum(weights.values()) == pytest.approx(1.0)


@pytest.mark.unit
def test_unknown_bucket_name_raises() -> None:
    """Requesting a non-registered bucket name raises BucketError."""
    buckets = SequenceBuckets(active=["general"])
    with pytest.raises(BucketError):
        buckets.weights(seq_len=2048, vocab_size=26112, requested=["nonexistent"])


@pytest.mark.unit
def test_weights_total_to_one() -> None:
    """Returned weights dict sums to 1.0 (probability simplex)."""
    buckets = SequenceBuckets(active=["general"])
    weights = buckets.weights(seq_len=2048, vocab_size=26112)
    assert abs(sum(weights.values()) - 1.0) < 1e-6


@pytest.mark.unit
def test_empty_active_raises() -> None:
    """No active buckets is an invalid configuration."""
    with pytest.raises(BucketError):
        SequenceBuckets(active=[])


@pytest.mark.unit
def test_isinstance_protocol() -> None:
    buckets = SequenceBuckets(active=["general"])
    assert isinstance(buckets, BucketProtocol)


@pytest.mark.unit
def test_opt_in_bucket_requires_explicit_enable() -> None:
    """Opt-in buckets (e.g. 'category_code') must be explicitly enabled."""
    buckets = SequenceBuckets(active=["general", "category_code"])
    weights = buckets.weights(seq_len=2048, vocab_size=26112)
    assert "category_code" in weights
    assert abs(sum(weights.values()) - 1.0) < 1e-6
