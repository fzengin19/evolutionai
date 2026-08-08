"""ProgressSink implementation (plan §3.6, status strip).

Buffers ``ProgressSnapshot`` rows in memory for the UI status strip
and optionally invokes a caller-supplied callback on each emission.
The buffer is bounded to ``max_rows`` so long-running growth loops
do not leak memory; older rows are dropped once the cap is reached.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

from evolutionai.core.interfaces.telemetry import ProgressSink

if TYPE_CHECKING:
    from evolutionai.core.types.progress import ProgressSnapshot


class InMemoryProgressSink(ProgressSink):
    """In-memory progress buffer with bounded retention and optional callback."""

    def __init__(
        self,
        *,
        max_rows: int = 10_000,
        on_emit: Callable[[ProgressSnapshot], None] | None = None,
    ) -> None:
        """Initialise an empty bounded buffer.

        ``max_rows`` caps the deque length so long-running growth
        loops cannot leak memory; rows are evicted FIFO.
        ``on_emit`` (if supplied) is invoked synchronously inside
        ``emit`` for downstream side-effects (file append, websocket
        broadcast, etc.). Callback errors are logged to stderr and do
        not propagate, because a telemetry sink must not crash the
        training loop on a downstream failure.
        """
        if max_rows <= 0:
            raise ValueError(f"max_rows must be positive, got {max_rows}")
        self._rows: deque[ProgressSnapshot] = deque(maxlen=int(max_rows))
        self._on_emit = on_emit

    def emit(self, snapshot: ProgressSnapshot) -> None:
        """Append ``snapshot`` to the buffer and invoke the optional callback."""
        self._rows.append(snapshot)
        if self._on_emit is not None:
            try:
                self._on_emit(snapshot)
            except (TypeError, ValueError) as exc:
                import sys

                print(
                    f"[ProgressSink] callback raised ({exc!r}); dropping callback error",
                    file=sys.stderr,
                )

    @property
    def rows(self) -> tuple[ProgressSnapshot, ...]:
        """Snapshot rows in insertion order (oldest first, bounded to ``max_rows``)."""
        return tuple(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def clear(self) -> None:
        self._rows.clear()


__all__ = ["InMemoryProgressSink"]
