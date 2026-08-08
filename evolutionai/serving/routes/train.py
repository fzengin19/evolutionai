"""Run control + telemetry endpoints (faz11-12 plan, Block B item 4).

Buttons-only contract: start / resume / stop take NO parameters beyond
the run id -- every training constant lives in the frozen spec. The
stop button writes the STOP sentinel (CommandBus); it never touches
the training process directly (master plan D5).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from evolutionai.serving.broadcaster import Broadcaster
from evolutionai.serving.commands import CommandBus
from evolutionai.serving.paths import RunPathError, list_run_ids
from evolutionai.serving.tasks import TaskError, TaskManager

# WebSocket follow cadence. The runner emits a step event every 50
# steps; 1 Hz polling is far below any freshness the charts can show.
WS_POLL_SECONDS = 1.0


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


def register_routes(
    app: FastAPI,
    *,
    task_manager: TaskManager,
    command_bus: CommandBus,
    broadcaster: Broadcaster,
    runs_root: Path,
) -> None:
    @app.get("/api/runs")
    def runs_index() -> dict[str, Any]:
        run_ids = list_run_ids(runs_root)
        return {
            "runs": [
                {
                    "run_id": rid,
                    "alive": task_manager.is_alive(rid),
                    "stop_requested": command_bus.stop_requested(rid),
                }
                for rid in run_ids
            ]
        }

    @app.get("/api/runs/{run_id:path}/telemetry")
    def run_telemetry(
        run_id: str, after_line: int = 0, after_byte: int = 0, limit: int = 5000,
    ) -> Any:
        try:
            return broadcaster.read(
                run_id, after_line=after_line, after_byte=after_byte, limit=limit,
            )
        except RunPathError as exc:
            return _error(404, str(exc))
        except ValueError as exc:
            return _error(400, str(exc))

    @app.get("/api/runs/{run_id:path}/eval")
    def run_eval(run_id: str) -> Any:
        try:
            return broadcaster.read_eval(run_id)
        except RunPathError as exc:
            return _error(404, str(exc))

    @app.get("/api/runs/{run_id:path}/status")
    def run_status(run_id: str) -> Any:
        try:
            info = task_manager.task_info(run_id)
        except RunPathError as exc:
            return _error(404, str(exc))
        return {
            "run_id": run_id,
            "task": info,
            "alive": bool(info and info.get("alive")),
            "stop_requested": command_bus.stop_requested(run_id),
        }

    def _start(run_id: str, *, resume: bool) -> Any:
        try:
            info = task_manager.start(run_id, resume=resume)
        except RunPathError as exc:
            return _error(404, str(exc))
        except TaskError as exc:
            return _error(409, str(exc))
        return {"run_id": run_id, "task": info}

    @app.post("/api/runs/{run_id:path}/start")
    def run_start(run_id: str) -> Any:
        return _start(run_id, resume=False)

    @app.post("/api/runs/{run_id:path}/resume")
    def run_resume(run_id: str) -> Any:
        return _start(run_id, resume=True)

    @app.post("/api/runs/{run_id:path}/stop")
    def run_stop(run_id: str) -> Any:
        try:
            result = command_bus.request_stop(run_id)
        except RunPathError as exc:
            return _error(404, str(exc))
        return {"run_id": run_id, **result}

    @app.websocket("/ws/runs/{run_id:path}")
    async def run_stream(websocket: WebSocket, run_id: str) -> None:
        await websocket.accept()
        try:
            after_line = int(websocket.query_params.get("after_line", 0))
        except ValueError:
            after_line = 0
        try:
            after_byte = int(websocket.query_params.get("after_byte", 0))
        except ValueError:
            after_byte = 0
        try:
            while True:
                # This persistent connection accumulates next_byte across polls, so
                # every poll after the first seeks past the already-sent prefix
                # instead of re-scanning the whole telemetry file (the live-follow
                # O(file)-per-poll path the audit flagged) -- independent of whether
                # the client sent after_byte.
                page = await asyncio.to_thread(
                    broadcaster.read, run_id, after_line=after_line,
                    after_byte=after_byte,
                )
                for event in page["events"]:
                    await websocket.send_text(json.dumps(event))
                after_line = int(page["next_line"])
                after_byte = int(page["next_byte"])
                if page["eof"]:
                    await asyncio.sleep(WS_POLL_SECONDS)
        except (WebSocketDisconnect, RunPathError):
            return
