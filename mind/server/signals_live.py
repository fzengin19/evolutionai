"""Live per-layer signal snapshot, for the web UI's signal panel.

Mirrors `tournament_live.py`'s pattern: the training engine writes the most
recent `SignalSnapshot` via `update(...)`; the web layer reads with
`snapshot()`. No-op until the engine first updates.

The collector ticks once per validation cadence — see Faz 13.A engine wire.
"""
from __future__ import annotations

import threading
import time
from typing import Any

from mind.signals.collector import SignalSnapshot


_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"step": None, "layers": [], "updated_at": None}


def snapshot() -> dict[str, Any]:
    with _LOCK:
        out = dict(_STATE)
        # Defensive shallow copy of layers list so callers can't mutate.
        out["layers"] = [dict(layer) for layer in out.get("layers", [])]
    return out


def update(snap: SignalSnapshot) -> None:
    """Engine calls this with the latest snapshot after each val tick."""
    payload = snap.to_dict()
    with _LOCK:
        _STATE["step"] = payload["step"]
        _STATE["layers"] = payload["layers"]
        _STATE["updated_at"] = time.time()


def clear() -> None:
    """Called when training ends — leave the last snapshot visible but
    flag idle. Tests also call this to start with a clean slate."""
    with _LOCK:
        _STATE.update({"step": None, "layers": [], "updated_at": None})
