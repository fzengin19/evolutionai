"""Run-directory path guard + shared per-run filenames (Faz 12).

Every route parameter that names a run resolves through
:func:`safe_run_dir`; anything that escapes the runs root (traversal,
absolute paths, symlink escapes) raises :class:`RunPathError` -- the
Faz 12 acceptance's path-traversal guard.

The per-run filenames live here (a serving module, not config) so
business logic never imports ``evolutionai.config`` (plan §3.8).
``TELEMETRY_FILE_NAME`` mirrors what ``scripts/train_base.py`` writes;
``STOP`` is owned by ``evolutionai.runtime.stop_sentinel``.
"""

from __future__ import annotations

from pathlib import Path

TASK_FILE_NAME = "task.json"
RUN_DESCRIPTOR_NAME = "run.json"
RUNNER_LOG_NAME = "runner.log"
TELEMETRY_FILE_NAME = "telemetry.jsonl"
# Capability-eval trajectory: written by the offline eval spawned at each
# checkpoint (scripts/eval_probes.py), read-only for the serving layer.
EVAL_EVENTS_FILE_NAME = "eval_events.jsonl"


class RunPathError(ValueError):
    """A run id that does not resolve inside the runs root."""


def safe_run_dir(runs_root: Path, run_id: str) -> Path:
    """Resolve ``run_id`` strictly inside ``runs_root``.

    ``run_id`` is a relative path like ``"base/main"``. The check is
    on the RESOLVED path (symlinks followed), so a symlink pointing
    outside the root is rejected too.
    """
    if not run_id or run_id.strip() != run_id:
        raise RunPathError(f"invalid run id: {run_id!r}")
    candidate = Path(run_id)
    if candidate.is_absolute() or any(part in ("..", "") for part in candidate.parts):
        raise RunPathError(f"invalid run id: {run_id!r}")
    root = runs_root.resolve()
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise RunPathError(f"run id escapes the runs root: {run_id!r}")
    return resolved


def list_run_ids(runs_root: Path) -> list[str]:
    """Run ids under the root: directories carrying a telemetry file,
    a task file, or a checkpoints dir (anything a runner ever touched).
    """
    root = runs_root.resolve()
    if not root.is_dir():
        return []
    found: set[str] = set()
    for marker in (
        TELEMETRY_FILE_NAME,
        TASK_FILE_NAME,
        RUN_DESCRIPTOR_NAME,
    ):
        for path in root.rglob(marker):
            if path.is_file():
                found.add(str(path.parent.relative_to(root)))
    for path in root.rglob("checkpoints"):
        if path.is_dir():
            found.add(str(path.parent.relative_to(root)))
    return sorted(found)
