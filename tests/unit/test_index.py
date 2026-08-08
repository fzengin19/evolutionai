"""DataIndex tests (plan §3 data layer, §6 Faz 1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from evolutionai.core.errors import IndexError as DataIndexError
from evolutionai.data.index import DataIndex


@pytest.mark.unit
def test_initial_index_has_zero_completed_rounds() -> None:
    idx = DataIndex(total_rounds=10, total_tokens=1_000_000)
    assert idx.completed_rounds == 0
    assert idx.total_rounds == 10


@pytest.mark.unit
def test_mark_round_completed_increments() -> None:
    idx = DataIndex(total_rounds=10, total_tokens=1_000_000)
    idx.mark_completed(0)
    idx.mark_completed(1)
    assert idx.completed_rounds == 2


@pytest.mark.unit
def test_mark_completed_out_of_range_raises() -> None:
    idx = DataIndex(total_rounds=10, total_tokens=1_000_000)
    with pytest.raises(DataIndexError):
        idx.mark_completed(10)
    with pytest.raises(DataIndexError):
        idx.mark_completed(-1)


@pytest.mark.unit
def test_mark_completed_twice_raises() -> None:
    idx = DataIndex(total_rounds=10, total_tokens=1_000_000)
    idx.mark_completed(2)
    with pytest.raises(DataIndexError):
        idx.mark_completed(2)


@pytest.mark.unit
def test_is_complete() -> None:
    idx = DataIndex(total_rounds=3, total_tokens=1_000_000)
    assert not idx.is_complete
    idx.mark_completed(0)
    idx.mark_completed(1)
    idx.mark_completed(2)
    assert idx.is_complete


@pytest.mark.unit
def test_save_and_load_round_trip(tmp_path: Path) -> None:
    p = tmp_path / "index.pkl"
    idx = DataIndex(total_rounds=10, total_tokens=1_000_000)
    idx.mark_completed(0)
    idx.mark_completed(3)
    idx.save(p)
    loaded = DataIndex.load(p)
    assert loaded.completed_rounds == 2
    assert loaded.total_rounds == 10


@pytest.mark.unit
def test_load_missing_file_raises(tmp_path: Path) -> None:
    p = tmp_path / "missing.pkl"
    with pytest.raises(DataIndexError):
        DataIndex.load(p)


@pytest.mark.unit
def test_constructor_rejects_non_positive_total_rounds() -> None:
    with pytest.raises(DataIndexError):
        DataIndex(total_rounds=0, total_tokens=1_000_000)
