"""Unit tests for the graceful-stop sentinel (faz11-12 plan D-B)."""

from __future__ import annotations

from pathlib import Path

import pytest

from evolutionai.runtime.stop_sentinel import (
    STOP_SENTINEL_NAME,
    StopSentinel,
)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_no_file_means_no_stop(tmp_path: Path) -> None:
    sentinel = StopSentinel(tmp_path, time_fn=_FakeClock())
    assert sentinel.requested() is False


def test_file_requests_stop_and_latches(tmp_path: Path) -> None:
    clock = _FakeClock()
    sentinel = StopSentinel(tmp_path, time_fn=clock)
    (tmp_path / STOP_SENTINEL_NAME).touch()
    assert sentinel.requested() is True
    # Deleting the file mid-shutdown must NOT un-stop the run.
    (tmp_path / STOP_SENTINEL_NAME).unlink()
    clock.now += 100.0
    assert sentinel.requested() is True


def test_polling_is_time_cached(tmp_path: Path) -> None:
    clock = _FakeClock()
    sentinel = StopSentinel(tmp_path, poll_interval_s=1.0, time_fn=clock)
    assert sentinel.requested() is False
    # The file appears, but the cache window has not elapsed: the
    # cached negative answer is returned (max one stat per interval).
    (tmp_path / STOP_SENTINEL_NAME).touch()
    clock.now += 0.5
    assert sentinel.requested() is False
    # After the window elapses the poll sees the file.
    clock.now += 0.6
    assert sentinel.requested() is True


def test_clear_stale_removes_leftover_and_returns_true(
    tmp_path: Path,
) -> None:
    (tmp_path / STOP_SENTINEL_NAME).touch()
    sentinel = StopSentinel(tmp_path, time_fn=_FakeClock())
    assert sentinel.clear_stale() is True
    assert not (tmp_path / STOP_SENTINEL_NAME).exists()
    assert sentinel.requested() is False
    # Nothing left to clear on a second call.
    assert sentinel.clear_stale() is False


def test_clear_stale_resets_latch(tmp_path: Path) -> None:
    clock = _FakeClock()
    sentinel = StopSentinel(tmp_path, time_fn=clock)
    (tmp_path / STOP_SENTINEL_NAME).touch()
    assert sentinel.requested() is True
    assert sentinel.clear_stale() is True
    clock.now += 5.0
    assert sentinel.requested() is False


def test_negative_poll_interval_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        StopSentinel(tmp_path, poll_interval_s=-1.0)
