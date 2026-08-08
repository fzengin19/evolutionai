"""torch.compile policy (per-block compile, eager fallback during probes)."""

from __future__ import annotations

from typing import Any


def compile_block(block: Any, *, mode: str = "default") -> Any:
    """Compile a single block; recompile only changed blocks on mutation."""
    raise NotImplementedError("runtime.compile.compile_block is a Phase 0 stub")
