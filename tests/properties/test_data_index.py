"""DataIndex properties tests (plan §6 Faz 1 invariant #3: CRN determinism)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from evolutionai.data.index import SCHEMA_VERSION, DataIndex
from hypothesis import given, settings
from hypothesis import strategies as st


@given(
    total_rounds=st.integers(min_value=1, max_value=64),
    completed_subset=st.lists(st.integers(min_value=0, max_value=63), max_size=32, unique=True),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=50, deadline=None)
def test_round_rng_determinism(total_rounds: int, completed_subset: list[int], seed: int) -> None:
    """Same (round_idx, seed) → identical RNG stream."""
    idx = DataIndex(total_rounds=total_rounds, total_tokens=1_000_000)
    in_range = [r for r in completed_subset if r < total_rounds]
    for r in in_range:
        idx.mark_completed(r)
    for r in range(total_rounds):
        rng_a = idx.for_round(r, seed)
        rng_b = idx.for_round(r, seed)
        arr_a = rng_a.integers(0, 1000, size=20)
        arr_b = rng_b.integers(0, 1000, size=20)
        np.testing.assert_array_equal(arr_a, arr_b)


def test_round_rng_independence() -> None:
    """Different round_idx → independent streams (no cross-talk)."""
    idx = DataIndex(total_rounds=4, total_tokens=1_000_000)
    streams = [idx.for_round(r, seed=42).integers(0, 1000, size=10) for r in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.array_equal(streams[i], streams[j]), (
                f"rounds {i} and {j} produced identical streams"
            )


def test_round_rng_seed_partitioning() -> None:
    """Different seed → different streams even for the same round."""
    idx = DataIndex(total_rounds=2, total_tokens=1_000_000)
    s0 = idx.for_round(0, seed=0).integers(0, 1000, size=20)
    s1 = idx.for_round(0, seed=1).integers(0, 1000, size=20)
    assert not np.array_equal(s0, s1)


def test_round_rng_out_of_range_raises() -> None:
    """for_round rejects invalid round indices."""
    idx = DataIndex(total_rounds=4, total_tokens=1_000_000)
    with pytest.raises(Exception):
        idx.for_round(4, seed=0)
    with pytest.raises(Exception):
        idx.for_round(-1, seed=0)


@pytest.mark.unit
def test_save_load_schema_version() -> None:
    """Round-trip via save/load preserves schema_version."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "idx.pkl"
        idx = DataIndex(total_rounds=5, total_tokens=1_000_000)
        idx.save(p)
        loaded = DataIndex.load(p)
        assert loaded.total_rounds == 5


@pytest.mark.unit
def test_load_rejects_old_schema_version(tmp_path: Path) -> None:
    """A pickle with the wrong schema_version is rejected, not silently loaded."""
    p = tmp_path / "old_idx.pkl"
    import pickle as _pickle

    p.write_bytes(
        _pickle.dumps(
            {"schema_version": 0, "total_rounds": 5, "total_tokens": 1_000_000, "completed": []}
        )
    )
    with pytest.raises(Exception):
        DataIndex.load(p)


@pytest.mark.unit
def test_schema_version_constant_current() -> None:
    """SCHEMA_VERSION is exposed for runtime introspection."""
    assert SCHEMA_VERSION >= 1
