"""In-flight tournament progress, for the web UI's evolution-tree pulse.

The orchestrator already writes the final arena_log when a tournament ends.
This module tracks the *partial* state during the tournament so the UI can
draw pulsing branches and fill scores as candidates finish probing.

Wiring:
  - The training engine constructs a `progress_cb` that calls `update(...)`
    on this module's singleton.
  - The orchestrator calls that cb at probe_start / probe_end / tournament_end.
  - The web route `GET /api/arena/current` returns the snapshot.

When no tournament is in flight, the snapshot is `{"in_flight": False}`.
"""
from __future__ import annotations

import threading
import time
from typing import Any

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"in_flight": False}


def snapshot() -> dict[str, Any]:
    with _LOCK:
        # Shallow copy is enough — UI only reads.
        out = dict(_STATE)
        if "candidates" in out:
            out["candidates"] = [dict(c) for c in out["candidates"]]
    return out


def begin(tournament_id: int, candidates: list[dict]) -> None:
    """Called when the orchestrator is about to start probing.

    `candidates` is the sampler's slate as dicts: [{slot_role, action}].
    """
    with _LOCK:
        _STATE.clear()
        _STATE.update({
            "in_flight": True,
            "tournament_id": int(tournament_id),
            "started_at": time.time(),
            "candidates": [
                {
                    "candidate_idx": i,
                    "slot_role": c.get("slot_role", ""),
                    "action": c.get("action"),
                    "probe_state": "queued",
                    "veto_reason": None,
                    "probe_wall_clock_sec": None,
                }
                for i, c in enumerate(candidates)
            ],
        })
    from mind.server import broadcaster
    broadcaster.publish("tournament_start", snapshot())


def mark_probing(candidate_idx: int) -> None:
    with _LOCK:
        if not _STATE.get("in_flight"):
            return
        c = _STATE["candidates"][candidate_idx]
        c["probe_state"] = "probing"
        c["probe_started_at"] = time.time()
    from mind.server import broadcaster
    broadcaster.publish("probe_start", {"candidate_idx": int(candidate_idx)})


def mark_done(candidate_idx: int, veto_reason: str | None, probe_wall_clock_sec: float) -> None:
    with _LOCK:
        if not _STATE.get("in_flight"):
            return
        c = _STATE["candidates"][candidate_idx]
        c["probe_state"] = "vetoed" if veto_reason else "done"
        c["veto_reason"] = veto_reason
        c["probe_wall_clock_sec"] = round(float(probe_wall_clock_sec), 2)
    from mind.server import broadcaster
    broadcaster.publish("probe_end", {"candidate_idx": int(candidate_idx), "veto_reason": veto_reason})


def end(reason: str, winner_action: str | None) -> None:
    """Tournament finished; UI continues to read full arena_log from this point."""
    with _LOCK:
        _STATE["in_flight"] = False
        _STATE["last_reason"] = reason
        _STATE["last_winner_action"] = winner_action
        _STATE["finished_at"] = time.time()
    from mind.server import broadcaster
    broadcaster.publish("tournament_end", {"reason": reason, "winner_action": winner_action})


def progress_cb_factory():
    """Build a single callable that maps run_tournament's event dicts to updates."""

    def _cb(event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "tournament_start":
            begin(event["tournament_id"], event.get("candidates", []))
        elif kind == "probe_start":
            mark_probing(event["candidate_idx"])
        elif kind == "probe_end":
            mark_done(
                event["candidate_idx"],
                event.get("veto_reason"),
                event.get("probe_wall_clock_sec", 0.0),
            )
        elif kind == "tournament_end":
            end(event.get("reason", ""), event.get("winner_action"))

    return _cb
