"""TaskManager.start concurrency and single-GPU exclusion.

Two (or many) concurrent start() calls for the SAME run_id must spawn EXACTLY ONE
process -- the per-run lock serializes the check-then-spawn so losers see the
winner's task and raise TaskError, instead of racing past the liveness check and
spawning a second trainer on one run dir.
"""

from __future__ import annotations

import os
import signal
import sys
import threading

import pytest
from evolutionai.serving.tasks import TaskError, TaskManager


def _command_for(run_dir_root):
    def command_for(run_id: str, resume: bool) -> list[str]:
        # A long-lived, harmless process whose cmdline mentions the run dir (so the
        # liveness pid-reuse guard recognises it as ours).
        marker = str(run_dir_root / run_id)
        return [sys.executable, "-c", f"import time; time.sleep(30)  # {marker}"]

    return command_for


@pytest.mark.integration
def test_concurrent_start_spawns_exactly_one_process(tmp_path) -> None:
    tm = TaskManager(tmp_path, command_for=_command_for(tmp_path))
    run_id = "run_race"
    n = 8
    results: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(n)

    def _attempt() -> None:
        barrier.wait()  # release all threads together
        try:
            info = tm.start(run_id)
            with lock:
                results.append(f"ok:{info['pid']}")
        except TaskError:
            with lock:
                results.append("refused")

    threads = [threading.Thread(target=_attempt) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    try:
        oks = [r for r in results if r.startswith("ok:")]
        refused = [r for r in results if r == "refused"]
        assert len(oks) == 1, f"exactly one start must win; got {results}"
        assert len(refused) == n - 1
        # Exactly one process was actually spawned + tracked.
        assert len(tm._procs) == 1
    finally:
        for proc in tm._procs.values():  # clean up the spawned sleeper(s)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass
            proc.wait(timeout=5.0)


@pytest.mark.integration
def test_different_runs_cannot_share_the_single_gpu(tmp_path) -> None:
    tm = TaskManager(tmp_path, command_for=_command_for(tmp_path))
    first = tm.start("experiment/one")
    try:
        with pytest.raises(TaskError, match="GPU is already occupied"):
            tm.start("experiment/two")
        assert len(tm._procs) == 1
    finally:
        proc = tm._procs[first["pid"]]
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()
        proc.wait(timeout=5.0)
