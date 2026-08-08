"""Full button-flow test against the real app (faz11-12 plan item 4).

A FAKE runner script stands in for train_base.py: it appends telemetry
events and honours the STOP sentinel through the SAME StopSentinel
class the real runner uses. The whole Start -> live telemetry -> Stop
-> Resume cycle is exercised through the HTTP surface with no GPU.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evolutionai.serving.app import create_app
from evolutionai.serving.broadcaster import Broadcaster
from evolutionai.serving.commands import CommandBus
from evolutionai.serving.tasks import TaskManager

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# The fake runner: emits a start event, then step events at 50 Hz,
# honours <run_dir>/STOP via the production StopSentinel (poll window
# shortened so the test stop is fast), exits 0 with a done event.
_FAKE_RUNNER = """
import json, sys, time
from pathlib import Path

sys.path.insert(0, {project_root!r})
from evolutionai.runtime.stop_sentinel import StopSentinel

run_dir = Path(sys.argv[1])
resume = len(sys.argv) > 2 and sys.argv[2] == "--resume"
run_dir.mkdir(parents=True, exist_ok=True)
telemetry = run_dir / "telemetry.jsonl"
sentinel = StopSentinel(run_dir, poll_interval_s=0.01)
if sentinel.clear_stale():
    pass

def emit(event):
    with telemetry.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, sort_keys=True) + "\\n")

emit({{"event": "resumed" if resume else "start"}})
for step in range(1, 2001):
    emit({{"event": "step", "step": step}})
    if sentinel.requested():
        emit({{"event": "done", "stopped_by_stop_request": True}})
        sys.exit(0)
    time.sleep(0.02)
emit({{"event": "done", "stopped_by_stop_request": False}})
"""


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    runner = tmp_path / "fake_runner.py"
    runner.write_text(
        _FAKE_RUNNER.format(project_root=str(PROJECT_ROOT)),
        encoding="utf-8",
    )
    runs_root = tmp_path / "runs"
    runs_root.mkdir()

    def command_for(run_id: str, resume: bool) -> list[str]:
        cmd = [sys.executable, str(runner), str(runs_root / run_id)]
        if resume:
            cmd.append("--resume")
        return cmd

    app = create_app(
        task_manager=TaskManager(runs_root, command_for=command_for),
        command_bus=CommandBus(runs_root),
        broadcaster=Broadcaster(runs_root),
        runs_root=runs_root,
    )
    return TestClient(app)


def _wait_for(predicate, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("condition not reached in time")


def _events(client: TestClient, run_id: str) -> list[dict]:
    resp = client.get(f"/api/runs/{run_id}/telemetry")
    assert resp.status_code == 200
    return resp.json()["events"]


@pytest.mark.integration
def test_start_stream_stop_resume_cycle(client: TestClient) -> None:
    run_id = "base/main"

    # ---- Start ----
    resp = client.post(f"/api/runs/{run_id}/start")
    assert resp.status_code == 200
    assert resp.json()["task"]["alive"] is True

    # Double-start refused while alive (409).
    resp = client.post(f"/api/runs/{run_id}/start")
    assert resp.status_code == 409

    # ---- Live telemetry flows ----
    _wait_for(
        lambda: any(e.get("event") == "step" for e in _events(client, run_id))
    )
    status = client.get(f"/api/runs/{run_id}/status").json()
    assert status["alive"] is True

    # The run shows up in the index.
    index = client.get("/api/runs").json()["runs"]
    assert any(r["run_id"] == run_id and r["alive"] for r in index)

    # ---- Stop via the sentinel button ----
    resp = client.post(f"/api/runs/{run_id}/stop")
    assert resp.status_code == 200
    _wait_for(
        lambda: not client.get(f"/api/runs/{run_id}/status").json()["alive"]
    )
    done = [
        e for e in _events(client, run_id) if e.get("event") == "done"
    ]
    assert done and done[-1]["stopped_by_stop_request"] is True

    # ---- Resume ----
    resp = client.post(f"/api/runs/{run_id}/resume")
    assert resp.status_code == 200
    _wait_for(
        lambda: any(
            e.get("event") == "resumed" for e in _events(client, run_id)
        )
    )
    # Clean up: stop the resumed run and wait for exit.
    client.post(f"/api/runs/{run_id}/stop")
    _wait_for(
        lambda: not client.get(f"/api/runs/{run_id}/status").json()["alive"]
    )


@pytest.mark.integration
def test_traversal_is_rejected_with_404(client: TestClient) -> None:
    resp = client.get("/api/runs/..%2F..%2Fetc/telemetry")
    assert resp.status_code == 404
    resp = client.post("/api/runs/..%2Fescape/start")
    assert resp.status_code == 404


@pytest.mark.integration
def test_websocket_streams_events(client: TestClient) -> None:
    run_id = "ws/demo"
    client.post(f"/api/runs/{run_id}/start")
    try:
        with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
            first = json.loads(ws.receive_text())
            assert first["event"] in ("start", "step")
            second = json.loads(ws.receive_text())
            assert second["event"] in ("start", "step")
    finally:
        client.post(f"/api/runs/{run_id}/stop")
        _wait_for(
            lambda: not client.get(
                f"/api/runs/{run_id}/status"
            ).json()["alive"]
        )


@pytest.mark.integration
def test_index_serves_dashboard(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
