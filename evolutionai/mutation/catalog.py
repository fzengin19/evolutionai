"""Mutation catalog: parses ``MutationDescriptor`` -> concrete operator class."""

from __future__ import annotations


def get_operator(kind: str) -> object:
    """Resolve a ``MutationKind`` enum value to its operator class."""
    raise NotImplementedError("mutation.catalog.get_operator is a Phase 0 stub")
