"""ProgressSink contract + InMemoryProgressSink behaviour (plan §3.6)."""

from __future__ import annotations

import pytest
from evolutionai.core.interfaces.telemetry import ProgressSink as ProgressSinkABC
from evolutionai.core.types.progress import ProgressSnapshot
from evolutionai.telemetry import progress as _progress_module


def _sink_cls() -> type:
    cls = getattr(_progress_module, "InMemoryProgressSink", None)
    if cls is None:
        pytest.skip(
            f"Phase 5 Wave 0 not yet implemented: {_progress_module.__name__}.InMemoryProgressSink"
        )
    return cls


def _snap(step: int, loss: float = 1.0, val_loss: float | None = None) -> ProgressSnapshot:
    return ProgressSnapshot(step=step, loss=loss, val_loss=val_loss, lr=1e-3, extras={})


def test_progress_sink_abc_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        ProgressSinkABC()  # type: ignore[abstract]


def test_in_memory_progress_sink_subclasses_contract() -> None:
    cls = _sink_cls()
    assert issubclass(cls, ProgressSinkABC)


def test_in_memory_progress_sink_rejects_non_positive_max_rows() -> None:
    cls = _sink_cls()
    with pytest.raises(ValueError):
        cls(max_rows=0)
    with pytest.raises(ValueError):
        cls(max_rows=-1)


def test_in_memory_progress_sink_appends_rows_in_order() -> None:
    cls = _sink_cls()
    sink = cls()
    sink.emit(_snap(1, loss=2.0))
    sink.emit(_snap(2, loss=1.5))
    sink.emit(_snap(3, loss=1.0))

    assert len(sink) == 3
    rows = sink.rows
    assert [r.step for r in rows] == [1, 2, 3]
    assert [r.loss for r in rows] == [2.0, 1.5, 1.0]


def test_in_memory_progress_sink_evicts_oldest_when_overflowing() -> None:
    cls = _sink_cls()
    sink = cls(max_rows=2)
    sink.emit(_snap(1))
    sink.emit(_snap(2))
    sink.emit(_snap(3))

    assert len(sink) == 2
    assert [r.step for r in sink.rows] == [2, 3]


def test_in_memory_progress_sink_invokes_callback() -> None:
    cls = _sink_cls()
    received: list[ProgressSnapshot] = []
    sink = cls(on_emit=received.append)

    snap = _snap(1, loss=0.5)
    sink.emit(snap)

    assert received == [snap]


def test_in_memory_progress_sink_callback_error_does_not_propagate() -> None:
    cls = _sink_cls()

    def _bad(_: ProgressSnapshot) -> None:
        raise TypeError("downstream sink exploded")

    sink = cls(on_emit=_bad)
    sink.emit(_snap(1))
    assert len(sink) == 1


def test_in_memory_progress_sink_clear_empties_buffer() -> None:
    cls = _sink_cls()
    sink = cls()
    sink.emit(_snap(1))
    sink.emit(_snap(2))
    sink.clear()
    assert len(sink) == 0
    assert sink.rows == ()
