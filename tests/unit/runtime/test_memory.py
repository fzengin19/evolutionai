"""VRAM observability tests (layer 1; plan §3.6, §3.9)."""

from __future__ import annotations

import pytest
import torch
from evolutionai.runtime import memory as memory_module
from evolutionai.runtime.memory import (
    configure_allocator,
    reset_peak,
    set_vram_limit_mb,
    vram_limit_mb,
    vram_snapshot,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True)
def _reset_peak_before_each_test() -> None:
    """Each test starts from a clean peak-memory counter."""
    reset_peak()
    set_vram_limit_mb(None)


@pytest.mark.unit
def test_configure_allocator_writes_env_variable() -> None:
    """The split-size policy is mirrored to PYTORCH_CUDA_ALLOC_CONF."""
    configure_allocator(max_split_size_mb=192)
    import os

    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "max_split_size_mb:192"


@pytest.mark.unit
def test_configure_allocator_rejects_non_positive_size() -> None:
    """Strict guard: a non-positive split size raises."""
    with pytest.raises(ValueError, match="must be positive"):
        configure_allocator(max_split_size_mb=0)
    with pytest.raises(ValueError, match="must be positive"):
        configure_allocator(max_split_size_mb=-1)


@pytest.mark.unit
def test_vram_limit_round_trip() -> None:
    """set_vram_limit_mb + vram_limit_mb round-trip the value."""
    assert vram_limit_mb() is None
    set_vram_limit_mb(8192)
    assert vram_limit_mb() == 8192
    set_vram_limit_mb(None)
    assert vram_limit_mb() is None


@pytest.mark.unit
def test_set_vram_limit_rejects_non_positive() -> None:
    """Non-positive limits are rejected (None is allowed)."""
    with pytest.raises(ValueError, match="must be positive or None"):
        set_vram_limit_mb(0)
    with pytest.raises(ValueError, match="must be positive or None"):
        set_vram_limit_mb(-4)


@pytest.mark.unit
def test_snapshot_returns_full_keyset_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """When CUDA is unavailable, every numeric field is zero and device is -1."""
    monkeypatch.setattr(memory_module.torch.cuda, "is_available", lambda: False)
    snap = vram_snapshot()
    assert set(snap.keys()) == {
        "device",
        "allocated_mb",
        "reserved_mb",
        "peak_allocated_mb",
        "peak_reserved_mb",
        "split_size_mb",
    }
    assert snap["device"] == -1
    assert snap["allocated_mb"] == 0.0
    assert snap["reserved_mb"] == 0.0
    assert snap["peak_allocated_mb"] == 0.0
    assert snap["peak_reserved_mb"] == 0.0


@pytest.mark.unit
def test_reset_peak_is_noop_when_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """reset_peak must not raise when CUDA is unavailable."""
    monkeypatch.setattr(memory_module.torch.cuda, "is_available", lambda: False)
    reset_peak()


@pytest.mark.unit
def test_vram_snapshot_reports_nonzero_peak_after_real_cuda_alloc() -> None:
    """Real CUDA alloc + reset_peak + new alloc must move peak_allocated_mb."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    reset_peak()
    # Other tests in the suite may legitimately still hold CUDA memory, so the
    # post-reset peak baseline is "current allocated", not necessarily 0
    # (reset_peak_memory_stats sets peak to the live allocation, not zero). The
    # invariant under test is that a fresh allocation MOVES the peak upward.
    baseline = vram_snapshot()["peak_allocated_mb"]

    payload = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    snap = vram_snapshot()
    assert snap["allocated_mb"] >= 60.0
    assert snap["peak_allocated_mb"] >= baseline + 60.0
    assert snap["peak_allocated_mb"] >= snap["allocated_mb"]
    assert snap["reserved_mb"] >= snap["allocated_mb"]
    assert snap["device"] == 0

    reset_peak()
    after_reset = vram_snapshot()
    assert after_reset["peak_allocated_mb"] == snap["allocated_mb"]

    del payload
    torch.cuda.empty_cache()


@pytest.mark.unit
def test_snapshot_uses_configured_split_size() -> None:
    """vram_snapshot echoes the configured split size even on CPU."""
    configure_allocator(max_split_size_mb=512)
    snap = vram_snapshot()
    assert snap["split_size_mb"] == 512