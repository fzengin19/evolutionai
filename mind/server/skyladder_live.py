"""Live SkyLadder ramp state, for the web UI's curriculum status box.

The engine writes:
  - `update_state(state)` once at training start and on every commit/ramp
  - `record_ramp(event)` whenever `apply_ramp` produces a transition event

The UI reads `snapshot()` and renders the active level chip + last ramp note.
"""
from __future__ import annotations

import threading
import time
from typing import Any

from mind.training.skyladder import SkyLadderState


_LOCK = threading.Lock()
_STATE: dict[str, Any] = {
    "active": False,
    "current_level": None,
    "max_seq_len": None,
    "commits_at_level": None,
    "last_ramp_step": None,
    "last_ramp_event": None,
    "updated_at": None,
}


def snapshot() -> dict[str, Any]:
    with _LOCK:
        out = dict(_STATE)
        # Shallow copy of nested event dict so UI can't mutate.
        if isinstance(out.get("last_ramp_event"), dict):
            out["last_ramp_event"] = dict(out["last_ramp_event"])
    return out


def update_state(state: SkyLadderState) -> None:
    with _LOCK:
        _STATE["active"] = True
        _STATE["current_level"] = state.current_level
        _STATE["max_seq_len"] = state.max_seq_len
        _STATE["commits_at_level"] = state.commits_at_level
        _STATE["last_ramp_step"] = state.last_ramp_step
        _STATE["updated_at"] = time.time()


def record_ramp(event: dict[str, Any]) -> None:
    with _LOCK:
        # Keep summary keys only — drop the heavy modules_reallocated map for UI.
        _STATE["last_ramp_event"] = {
            "step": event.get("step"),
            "to_level": event.get("to_level"),
            "to_max_seq_len": event.get("to_max_seq_len"),
            "reason": event.get("reason"),
        }
        _STATE["updated_at"] = time.time()


def clear() -> None:
    with _LOCK:
        _STATE.update({
            "active": False,
            "current_level": None,
            "max_seq_len": None,
            "commits_at_level": None,
            "last_ramp_step": None,
            "last_ramp_event": None,
            "updated_at": None,
        })
