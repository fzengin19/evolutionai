"""TaskManager: detached-subprocess run execution (faz11-12 plan D-A).

The trainer runs as a DETACHED subprocess (own session id), so a
multi-day GPU run survives server restarts/redeploys. The manager
records ``{pid, cmd, started_unix, kind}`` to ``<run_dir>/task.json``
and re-attaches after a server restart by re-reading that file and
checking pid liveness (plus a cmdline cross-check against pid reuse).

DI per plan §3.8: the actual command line for a run kind comes from an
injected ``command_for(run_id, resume)`` callable (the entrypoint
script owns the python-executable + script-path decision); tests inject
a fake runner. ``clock`` is injectable for deterministic tests.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evolutionai.runtime.atomic_io import atomic_write_text
from evolutionai.serving.paths import (
    RUNNER_LOG_NAME,
    TASK_FILE_NAME,
    safe_run_dir,
)


class TaskError(RuntimeError):
    """Illegal task operation (e.g. starting an already-live run)."""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # ``kill(pid, 0)`` succeeds on ZOMBIES (exited children not yet
    # reaped) -- a stopped runner spawned by this very server would
    # otherwise read as alive forever. A zombie is a dead task.
    return not _pid_zombie(pid)


def _pid_zombie(pid: int) -> bool:
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
    except OSError:
        return False
    for line in status.splitlines():
        if line.startswith("State:"):
            return line.split(":", 1)[1].strip().startswith("Z")
    return False


def _pid_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace")


class TaskManager:
    """Spawn / attach / observe detached runner subprocesses."""

    def __init__(
        self,
        runs_root: Path,
        *,
        command_for: Callable[[str, bool], list[str]],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._runs_root = Path(runs_root)
        self._command_for = command_for
        self._clock = clock
        # Popen handles for tasks spawned by THIS process: polled on
        # every liveness query so exited children are reaped (no
        # zombies). Re-attached tasks (server restart) have no handle
        # -- they were reparented to init and need no reaping.
        self._procs: dict[int, subprocess.Popen] = {}
        # Per-run start lock: serializes the check-then-spawn in ``start`` so two
        # concurrent requests for the SAME run_id cannot both pass the liveness check
        # and spawn two trainers on one run dir. ``_locks_mutex`` guards lazy creation
        # of the per-run locks.
        self._locks_mutex = threading.Lock()
        self._run_locks: dict[str, threading.Lock] = {}
        # One physical GPU serves this dashboard. Serialize starts across all
        # run ids so two different experiments cannot race into CUDA together.
        self._global_start_lock = threading.Lock()

    def _start_lock_for(self, run_id: str) -> threading.Lock:
        with self._locks_mutex:
            lock = self._run_locks.get(run_id)
            if lock is None:
                lock = threading.Lock()
                self._run_locks[run_id] = lock
            return lock

    # -- queries ---------------------------------------------------------

    def task_info(self, run_id: str) -> dict[str, Any] | None:
        """The recorded task for ``run_id`` + liveness, or None."""
        run_dir = safe_run_dir(self._runs_root, run_id)
        task_path = run_dir / TASK_FILE_NAME
        if not task_path.exists():
            return None
        try:
            info = json.loads(task_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        pid = int(info.get("pid", -1))
        proc = self._procs.get(pid)
        if proc is not None:
            proc.poll()  # reap if exited
        alive = pid > 0 and _pid_alive(pid)
        if alive:
            # Guard against pid reuse: the live process must still be
            # the runner we spawned (its cmdline mentions the run dir
            # or the recorded script).
            cmdline = _pid_cmdline(pid)
            recorded = info.get("cmd") or []
            probe = str(recorded[-1]) if recorded else str(run_dir)
            if cmdline and probe not in cmdline and str(run_dir) not in cmdline:
                alive = False
        info["alive"] = bool(alive)
        return info

    def is_alive(self, run_id: str) -> bool:
        info = self.task_info(run_id)
        return bool(info and info.get("alive"))

    def any_alive(self, run_ids: list[str]) -> bool:
        """Device-rule input (plan D-E): is ANY tracked run training?"""
        return any(self.is_alive(rid) for rid in run_ids)

    # -- commands --------------------------------------------------------

    def start(self, run_id: str, *, resume: bool = False) -> dict[str, Any]:
        """Spawn the runner for ``run_id`` detached; record task.json.

        Refuses when any live task already occupies the single GPU.

        A global lock protects the device-level check and the per-run lock
        protects one run's checkpoint stream.
        """
        with self._global_start_lock:
            with self._start_lock_for(run_id):
                existing = self.task_info(run_id)
                if existing and existing.get("alive"):
                    raise TaskError(
                        f"run {run_id!r} already has a live task (pid {existing.get('pid')})"
                    )
                for task_path in self._runs_root.rglob(TASK_FILE_NAME):
                    other_id = str(task_path.parent.relative_to(self._runs_root))
                    if other_id != run_id and self.is_alive(other_id):
                        raise TaskError(f"GPU is already occupied by run {other_id!r}")
                run_dir = safe_run_dir(self._runs_root, run_id)
                run_dir.mkdir(parents=True, exist_ok=True)
                cmd = [str(c) for c in self._command_for(run_id, resume)]
                log_path = run_dir / RUNNER_LOG_NAME
                with log_path.open("ab") as log_fh:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                self._procs[int(proc.pid)] = proc
                info = {
                    "pid": int(proc.pid),
                    "cmd": cmd,
                    "kind": "resume" if resume else "start",
                    "started_unix": float(self._clock()),
                }
                task_path = run_dir / TASK_FILE_NAME
                # Atomic + durable (temp -> fsync(file) -> replace -> fsync(parent
                # dir), preserving the task record across a power failure.
                atomic_write_text(task_path, json.dumps(info, indent=2, sort_keys=True))
                return dict(info, alive=True)
