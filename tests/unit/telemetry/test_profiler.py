"""Profiler (CUDA-event based) tests (layer 1; plan §3.6, §3.9)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from evolutionai.core.interfaces.telemetry import TelemetrySink
from evolutionai.telemetry.profiler import ProfileStats, Profiler

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class _RecordingSink(TelemetrySink):
    """Test sink that records every emitted event."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def emit(self, event: dict) -> None:
        self.events.append(event)


def _fast_op() -> torch.Tensor:
    """A cheap GPU op (sum of small tensors)."""
    return torch.zeros(64, device=DEVICE).sum()


def _slow_op() -> torch.Tensor:
    """A deliberately-expensive GPU op (large matmul + sum)."""
    x = torch.randn(2048, 2048, device=DEVICE)
    y = torch.randn(2048, 2048, device=DEVICE)
    return (x @ y).sum()


@pytest.mark.unit
def test_profiler_skips_warmup_samples() -> None:
    """The first ``warmup_steps`` invocations of any label are not recorded."""
    profiler = Profiler(warmup_steps=2)

    for _ in range(2):
        profiler.step(_fast_op, label="fast")
    assert "fast" in profiler.stats
    assert profiler.stats["fast"].samples == 0
    assert profiler.stats["fast"].warmup_skipped == 2

    profiler.step(_fast_op, label="fast")
    assert profiler.stats["fast"].samples == 1
    assert profiler.stats["fast"].warmup_skipped == 2


@pytest.mark.unit
def test_profiler_treats_labels_independently() -> None:
    """Each label has its own warmup counter."""
    profiler = Profiler(warmup_steps=1)

    profiler.step(_fast_op, label="fast")
    profiler.step(_slow_op, label="slow")
    assert profiler.stats["fast"].samples == 0
    assert profiler.stats["slow"].samples == 0

    profiler.step(_fast_op, label="fast")
    profiler.step(_slow_op, label="slow")
    assert profiler.stats["fast"].samples == 1
    assert profiler.stats["slow"].samples == 1


@pytest.mark.unit
def test_profiler_ranks_slow_above_fast_on_cuda() -> None:
    """Report() places the slower label first when sorted by total_ms."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    profiler = Profiler(warmup_steps=1)

    for _ in range(3):
        profiler.step(_fast_op, label="fast")
        profiler.step(_slow_op, label="slow")

    rows = profiler.report(sort_by="total_ms")
    assert len(rows) == 2
    assert rows[0].label == "slow"
    assert rows[1].label == "fast"
    assert rows[0].total_ms > rows[1].total_ms


@pytest.mark.unit
def test_profiler_records_peak_vram_delta() -> None:
    """Peak VRAM delta is recorded around each step on CUDA."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    profiler = Profiler(warmup_steps=0)

    def alloc_and_free() -> None:
        payload = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        del payload

    for _ in range(3):
        profiler.step(alloc_and_free, label="alloc")

    stats = profiler.stats["alloc"]
    assert stats.samples == 3
    assert stats.peak_mb > 0.0


@pytest.mark.unit
def test_profiler_passes_through_return_value() -> None:
    """step() returns the wrapped function's result unchanged."""
    profiler = Profiler(warmup_steps=0)
    result = profiler.step(lambda: 42, label="noop")
    assert result == 42


@pytest.mark.unit
def test_profiler_emits_events_through_sink() -> None:
    """Recorded samples are forwarded to the optional TelemetrySink."""
    sink = _RecordingSink()
    profiler = Profiler(warmup_steps=0, sink=sink)

    profiler.step(_fast_op, label="fast")
    profiler.step(_fast_op, label="fast")

    assert len(sink.events) == 2
    for event in sink.events:
        assert event["event"] == "profile_event"
        assert event["label"] == "fast"
        assert "elapsed_ms" in event
        assert "peak_delta_mb" in event


@pytest.mark.unit
def test_profiler_does_not_emit_during_warmup() -> None:
    """The sink only sees samples past the warmup threshold."""
    sink = _RecordingSink()
    profiler = Profiler(warmup_steps=2, sink=sink)

    for _ in range(2):
        profiler.step(_fast_op, label="fast")
    assert sink.events == []

    profiler.step(_fast_op, label="fast")
    assert len(sink.events) == 1


@pytest.mark.unit
def test_profiler_sink_callback_error_does_not_break_step() -> None:
    """A broken sink must not crash the step path."""

    class _Broken(TelemetrySink):
        def emit(self, event: dict) -> None:
            raise RuntimeError("sink exploded")

    profiler = Profiler(warmup_steps=0, sink=_Broken())
    profiler.step(_fast_op, label="fast")


@pytest.mark.unit
def test_profiler_format_report_includes_all_labels() -> None:
    """format_report renders one row per recorded label, sorted by total_ms."""
    profiler = Profiler(warmup_steps=0)
    for _ in range(3):
        profiler.step(_fast_op, label="alpha")
        profiler.step(_slow_op, label="beta")

    text = profiler.format_report()
    assert "alpha" in text
    assert "beta" in text
    lines = text.splitlines()
    header_idx = next(i for i, line in enumerate(lines) if line.startswith("label"))
    alpha_idx = next(i for i, line in enumerate(lines) if line.startswith("alpha"))
    beta_idx = next(i for i, line in enumerate(lines) if line.startswith("beta"))
    assert header_idx < beta_idx < alpha_idx


@pytest.mark.unit
def test_profiler_format_report_empty() -> None:
    """format_report returns a sentinel string when no samples were recorded."""
    profiler = Profiler(warmup_steps=0)
    assert profiler.format_report() == "profiler: no samples recorded"


@pytest.mark.unit
def test_profiler_report_rejects_unknown_sort_key() -> None:
    """report() validates its ``sort_by`` argument."""
    profiler = Profiler(warmup_steps=0)
    with pytest.raises(ValueError, match="sort_by must be one of"):
        profiler.report(sort_by="bogus")


@pytest.mark.unit
def test_profiler_sort_by_peak_mb_returns_heavy_label_first() -> None:
    """A heavier peak-MB label is ranked first under sort_by='peak_mb'."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    profiler = Profiler(warmup_steps=0)

    def heavy_alloc() -> None:
        payload = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        del payload

    def light_alloc() -> None:
        payload = torch.zeros(64, dtype=torch.uint8, device="cuda")
        del payload

    for _ in range(2):
        profiler.step(light_alloc, label="light")
        profiler.step(heavy_alloc, label="heavy")

    heavy_stats = profiler.stats["heavy"]
    light_stats = profiler.stats["light"]
    assert heavy_stats.peak_mb >= light_stats.peak_mb

    rows = profiler.report(sort_by="peak_mb")
    labels = [row.label for row in rows]
    assert labels.index("heavy") < labels.index("light")


@pytest.mark.unit
def test_profiler_reset_clears_state() -> None:
    """reset() returns the profiler to an empty state."""
    profiler = Profiler(warmup_steps=0)
    profiler.step(_fast_op, label="fast")
    assert profiler.stats

    profiler.reset()
    assert profiler.stats == {}
    assert profiler.call_count == 0
    assert profiler.format_report() == "profiler: no samples recorded"


@pytest.mark.unit
def test_profile_stats_default_aggregates_are_zero() -> None:
    """A freshly-created ProfileStats has zero aggregates."""
    stats = ProfileStats(label="x")
    assert stats.samples == 0
    assert stats.mean_ms == 0.0
    assert stats.median_ms == 0.0
    assert stats.max_ms == 0.0
    assert stats.total_ms == 0.0
    assert stats.peak_mb == 0.0
    assert stats.mean_peak_mb == 0.0


@pytest.mark.unit
def test_profiler_caches_label_on_repeated_calls() -> None:
    """Repeated calls to the same label accumulate in a single bucket."""
    profiler = Profiler(warmup_steps=0)
    for _ in range(5):
        profiler.step(_fast_op, label="alpha")
    assert "alpha" in profiler.stats
    assert profiler.stats["alpha"].samples == 5


@pytest.mark.unit
def test_profiler_cpu_fallback_does_not_break() -> None:
    """A function whose only side-effect is incrementing a counter
    completes cleanly on a CPU-only path. The optional CPU fallback
    test confirms the perf_counter branch compiles; on a CUDA host the
    CUDA branch is exercised, so we only assert non-negativity here.
    """
    profiler = Profiler(warmup_steps=0)
    counter = {"n": 0}

    def inc() -> None:
        counter["n"] += 1

    for _ in range(3):
        profiler.step(inc, label="inc")

    assert counter["n"] == 3
    assert profiler.stats["inc"].samples == 3


@pytest.mark.unit
def test_profiler_default_label_is_step() -> None:
    """When no label is supplied, the default label is 'step'."""
    profiler = Profiler(warmup_steps=0)
    profiler.step(_fast_op)
    assert "step" in profiler.stats


@pytest.mark.unit
def test_profiler_step_forwards_args_and_kwargs() -> None:
    """step() passes positional and keyword arguments to the wrapped callable."""
    profiler = Profiler(warmup_steps=0)

    def add(a: int, b: int = 0) -> int:
        return a + b

    result = profiler.step(add, 2, b=3, label="add")
    assert result == 5