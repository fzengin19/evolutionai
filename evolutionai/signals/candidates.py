"""Candidate detector: turns collected signals into ``MutationDescriptor`` candidates."""

from __future__ import annotations

from typing import Any


class CandidateDetector:
    """Map a sequence of ``SignalSnapshot`` to candidate mutations."""

    def __init__(self) -> None:
        raise NotImplementedError("CandidateDetector is a Phase 0 stub")

    def detect(self, *args: object, **kwargs: object) -> Any:
        """Return a list of ``MutationDescriptor`` candidates."""
        raise NotImplementedError("CandidateDetector.detect is a Phase 0 stub")
