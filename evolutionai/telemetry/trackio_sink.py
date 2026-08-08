"""Trackio (or compatible) external sink for metrics."""

from __future__ import annotations

from evolutionai.core.types.progress import ProgressSnapshot


class TrackioSink:
    """Bridge from ProgressSink to a Trackio run."""

    def __init__(self, project: str, run_name: str) -> None:
        """Open a Trackio run."""
        raise NotImplementedError("TrackioSink is a Phase 0 stub")

    def emit(self, snapshot: ProgressSnapshot) -> None:
        """Push a snapshot to Trackio."""
        raise NotImplementedError("TrackioSink.emit is a Phase 0 stub")
