"""Faz 13.B — per-layer signal snapshot route.

Reads the singleton populated by the training engine at each val tick. UI
polls this for the live signal panel (entropy / grad_norm / saturation per
layer). Returns idle state when no training is running or evolution mode is
off.
"""
from __future__ import annotations

from fastapi import APIRouter

from mind.server import signals_live


router = APIRouter()


@router.get("/latest")
async def get_latest() -> dict:
    """Most recent per-layer signal snapshot.

    Output shape:
      { "step": int | null, "updated_at": float | null,
        "layers": [{"layer_idx": int, "attn_entropy": float,
                    "grad_norm": float, "saturation": float}, ...] }
    """
    return signals_live.snapshot()
