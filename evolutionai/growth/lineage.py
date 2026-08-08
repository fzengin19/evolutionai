"""Lineage — genealogical log of accepted mutations.

Pure-composition orchestrator (NO ABC per plan section 3.8).
"""

from __future__ import annotations


class Lineage:
    """Records every integrated mutation; powers retrospective analysis."""

    def __init__(self) -> None:
        raise NotImplementedError("Lineage is a Phase 0 stub")

    def record(self, *args: object, **kwargs: object) -> None:
        """Append an accepted-mutation entry to the lineage log."""
        raise NotImplementedError("Lineage.record is a Phase 0 stub")
