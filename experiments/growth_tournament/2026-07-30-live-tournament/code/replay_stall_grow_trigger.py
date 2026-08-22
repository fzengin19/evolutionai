"""Offline replay of the StallGrowTrigger rule against a real round log.

Turns the plan's "replay says round N" claim into a committed artifact
plus a deterministic test fixture (PLAN_STALL_GROW_TRIGGER.md rev2,
section 5.2 -- the critique's "artifacts must not stay in the
worktree" lesson).

The replay feeds the trigger the run's OWN recorded telemetry: each
round's ``val_loss`` extends the history, and the recorded
``grad_cv`` / ``grad_live_blocks`` / mean shadow ``grad_rms_per_block``
become that round's closure values. On every fire the segment is
reset (``note_growth_event``) exactly like the engine would after a
commit.

Usage:
    python3 replay_stall_grow_trigger.py \
        --round-log ../../../runs/<run>/round_log.jsonl \
        --output ../../../runs/<run>/results/stall_grow_replay.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from relative_slowdown_detector import RelativeSlowdownDetector
from stall_grow_trigger import (
    DEFAULT_STALL_K,
    DEFAULT_STALL_RATIO,
    StallGrowTrigger,
)

__all__ = ["replay_round_log"]


def _mean_grad_rms(shadow: dict[str, Any] | None) -> float | None:
    values = (shadow or {}).get("grad_rms_per_block") or []
    finite = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return None
    return sum(finite) / len(finite)


def replay_round_log(
    round_log_path: Path,
    *,
    stall_ratio: float = DEFAULT_STALL_RATIO,
    stall_k: int = DEFAULT_STALL_K,
    smoothing: int = 4,
) -> dict[str, Any]:
    """Replay the rule over a round_log; returns a JSON-safe dict.

    Accepts both formats the project produces: newline-delimited JSONL
    (the live ``round_log.jsonl``) and a plain JSON array of row dicts
    (the trimmed fixtures under ``fixtures/``).
    """
    text = round_log_path.read_text()
    if text.lstrip().startswith("["):
        rows = json.loads(text)
    else:
        rows = [
            json.loads(line) for line in text.splitlines() if line.strip()
        ]
    telemetry: list[dict[str, Any]] = []
    for row in rows:
        telemetry.append(
            {
                "round": row.get("round_index_global"),
                "val_loss": row.get("val_loss"),
                "grad_cv": row.get("grad_cv"),
                "grad_live": row.get("grad_live_blocks"),
                "grad_rms": _mean_grad_rms(row.get("shadow")),
            }
        )
    # Skip rounds without a val_loss (fresh segments) for the history
    # stream, but keep the round labels aligned.
    history: list[float] = []
    fires: list[dict[str, Any]] = []
    state: dict[str, Any] = {"cursor": 0}

    def _closure(field: str) -> Any:
        def _read() -> Any:
            cursor = state["cursor"]
            if cursor >= len(telemetry):
                return None
            return telemetry[cursor - 1][field] if cursor else None

        return _read

    inner = RelativeSlowdownDetector(
        grad_cv_fn=_closure("grad_cv"),
        grad_live_fn=_closure("grad_live"),
        smoothing=smoothing,
    )
    trigger = StallGrowTrigger(
        inner,
        grad_rms_fn=_closure("grad_rms"),
        stall_ratio=stall_ratio,
        stall_k=stall_k,
        smoothing=smoothing,
    )
    for index, entry in enumerate(telemetry):
        value = entry["val_loss"]
        state["cursor"] = index + 1
        if value is None or not math.isfinite(float(value)):
            continue
        history.append(float(value))
        fired = trigger.should_grow(history=list(history))
        latest = trigger.latest
        if fired:
            fires.append(
                {
                    "round_index_global": entry["round"],
                    "reason": latest["reason"],
                    "grace_fired": latest["grace_fired"],
                    "ratio": latest["ratio"],
                    "grad_cv": latest["grad_cv"],
                    "grad_rms": latest["grad_rms"],
                }
            )
            trigger.note_growth_event(len(history))
    return {
        "round_log": str(round_log_path),
        "params": {
            "stall_ratio": stall_ratio,
            "stall_k": stall_k,
            "smoothing": smoothing,
        },
        "rounds_replayed": len(history),
        "fire_rounds_global": [f["round_index_global"] for f in fires],
        "fires": fires,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--stall-ratio", type=float, default=DEFAULT_STALL_RATIO)
    parser.add_argument("--stall-k", type=int, default=DEFAULT_STALL_K)
    args = parser.parse_args()
    result = replay_round_log(
        args.round_log,
        stall_ratio=args.stall_ratio,
        stall_k=args.stall_k,
    )
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
