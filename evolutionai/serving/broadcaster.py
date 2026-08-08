"""Broadcaster: offset-based reader/follower of telemetry.jsonl (D-C).

The runner is the ONLY writer; the broadcaster reads. One code path
serves both transports: ``read(after_line)`` returns parsed events +
the next offset (REST backfill), and the WebSocket route simply calls
it in a poll loop -- charts backfill and live-follow through the same
function.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evolutionai.serving.paths import (
    EVAL_EVENTS_FILE_NAME,
    TELEMETRY_FILE_NAME,
    safe_run_dir,
)

# Hard cap per read: a multi-day run's telemetry can reach millions of
# lines; a single REST call never returns more than this (the client
# pages with ``after_line``).
MAX_EVENTS_PER_READ = 5000


class Broadcaster:
    """Stateless telemetry reader (offsets live with the client)."""

    def __init__(self, runs_root: Path) -> None:
        self._runs_root = Path(runs_root)

    def telemetry_path(self, run_id: str) -> Path:
        return safe_run_dir(self._runs_root, run_id) / TELEMETRY_FILE_NAME

    def read(
        self,
        run_id: str,
        *,
        after_line: int = 0,
        after_byte: int = 0,
        limit: int = MAX_EVENTS_PER_READ,
    ) -> dict[str, Any]:
        """Events after 1-based line offset ``after_line``.

        Returns ``{"events": [...], "next_line": N, "next_byte": B, "eof": bool}``.
        ``next_line``/``next_byte`` are passed back as the next
        ``after_line``/``after_byte``.

        Byte-offset fast-path: telemetry is append-only (the runner is the ONLY
        writer), so a following client that passes back ``after_byte`` lets the reader
        ``seek`` straight past the bytes it already consumed instead of re-reading the
        whole file from line 1 every poll (an O(file) scan that a multi-day run makes
        pathological). ``after_byte`` must be the end-of-line-``after_line`` offset a
        previous call returned; if it is 0 (a first connect / old client) or no longer
        valid (file shorter -- a rotation), the reader falls back to the full scan +
        line skip, so the result is identical either way. Malformed / torn-tail lines
        are handled exactly as before (offsets count COMPLETE lines only)."""
        if after_line < 0:
            raise ValueError(f"after_line must be >= 0, got {after_line}")
        if after_byte < 0:
            raise ValueError(f"after_byte must be >= 0, got {after_byte}")
        limit = max(1, min(int(limit), MAX_EVENTS_PER_READ))
        path = self.telemetry_path(run_id)
        events: list[dict[str, Any]] = []
        line_no = 0
        byte_pos = 0
        if path.exists():
            # Valid fast-path only if the offset still points inside the file.
            fast = after_byte > 0 and after_byte <= path.stat().st_size
            with path.open("rb") as fh:
                if fast:
                    fh.seek(after_byte)
                    line_no = int(after_line)     # bytes already consumed == after_line lines
                    byte_pos = int(after_byte)
                while len(events) < limit:
                    raw = fh.readline()
                    if not raw:
                        break                     # EOF
                    if not raw.endswith(b"\n"):
                        break                     # torn tail: re-read once complete
                    line_no += 1
                    byte_pos += len(raw)
                    if line_no <= after_line:
                        continue                  # legacy prefix skip (fast-path never here)
                    try:
                        events.append(json.loads(raw.decode("utf-8", errors="replace")))
                    except ValueError:
                        continue                  # malformed: skip but keep the offset
        return {
            "events": events,
            "next_line": int(max(after_line, line_no)),
            "next_byte": int(max(after_byte, byte_pos)),
            "eof": len(events) < limit,
        }

    def read_eval(self, run_id: str) -> dict[str, Any]:
        """All capability-eval events for a run (whole file, no paging).

        eval_events.jsonl is written by the offline eval spawned at each
        checkpoint; it grows by a few dozen lines per checkpoint, so the
        whole file is cheap to return. Malformed lines are skipped.
        """
        path = safe_run_dir(self._runs_root, run_id) / EVAL_EVENTS_FILE_NAME
        events: list[dict[str, Any]] = []
        if path.exists():
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    if not raw.endswith("\n"):
                        break
                    try:
                        events.append(json.loads(raw))
                    except ValueError:
                        continue
        return {"events": events}
