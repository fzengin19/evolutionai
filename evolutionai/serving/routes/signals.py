"""Signal endpoints (telemetry, metrics, traces)."""

from __future__ import annotations


def register_routes(*args: object, **kwargs: object) -> object:
    """Attach signal-related endpoints to the FastAPI app."""
    raise NotImplementedError("evolutionai.serving.routes.signals is a Phase 0 stub")
