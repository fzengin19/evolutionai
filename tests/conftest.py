"""Pytest configuration: shared fixtures and the strict-markers guard (plan §3.9-B)."""

from __future__ import annotations

from pathlib import Path

import pytest

ALLOWED_MARKERS = frozenset({"unit", "integration", "properties", "e2e"})


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Fail on unknown markers and auto-mark untagged tests as ``unit``."""
    for item in items:
        existing = {m.name for m in item.iter_markers()}
        unknown = existing - ALLOWED_MARKERS - {"parametrize", "skip", "xfail", "slow"}
        if unknown:
            raise pytest.UsageError(
                f"Test {item.nodeid!r} uses forbidden marker(s) {sorted(unknown)!r}; "
                f"allowed markers are {sorted(ALLOWED_MARKERS)}."
            )
        if not (existing & ALLOWED_MARKERS):
            item.add_marker(pytest.mark.unit)


@pytest.fixture
def random_seed() -> int:
    """Fixed RNG seed (42) used by determinism-sensitive tests."""
    return 42


@pytest.fixture
def device() -> str:
    """Compute device string, defaulting to CPU when CUDA is unavailable."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@pytest.fixture
def tmp_path(tmp_path: Path) -> Path:
    """Re-export pytest's built-in ``tmp_path`` for ergonomic imports."""
    return tmp_path
