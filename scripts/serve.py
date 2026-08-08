#!/usr/bin/env python3
"""THE web-server entrypoint (Faz 12) -- flagless by design.

    python scripts/serve.py

Serves the dashboard + run-control API on the fixed host/port from
``evolutionai/config/serving.py`` (No Knob Creep: changing them is a
deliberate commit, not a CLI flag). This script is the serving layer's
COMPOSITION ROOT: it constructs TaskManager / CommandBus / Broadcaster
and hands them to ``create_app`` -- the import-linter layer contract
puts ``serving`` above ``orchestration``, so the app cannot be
composed inside ``orchestration/wiring.py``.

The trainer subprocess uses THIS interpreter (``sys.executable``):
launch the server from the venv the runs should use (the mamba venv
for fused kernels -- see scripts/setup_mamba_env.sh).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_BASE_SCRIPT = PROJECT_ROOT / "scripts" / "train_base.py"
DYNAMIC_EXIT_RUN_ID = "experiments/dynamic-exit-from-scratch-coadapt"
DYNAMIC_EXIT_SCRIPT = (
    PROJECT_ROOT
    / "experiments"
    / "dynamic_exit"
    / "2026-07-09-from-scratch-coadapt"
    / "code"
    / "runner.py"
)
AVAILABLE_RUNS = {
    "base/main": {
        "label": "Historical base training",
        "script": TRAIN_BASE_SCRIPT,
    },
    DYNAMIC_EXIT_RUN_ID: {
        "label": "From-scratch co-adaptive exit",
        "script": DYNAMIC_EXIT_SCRIPT,
    },
}


def run_command(run_id: str, resume: bool) -> list[str]:
    """The exact runner command the Start/Resume buttons execute.

    Both buttons produce the SAME command: the runner auto-resumes when a
    checkpoint exists in the run dir and starts fresh otherwise (No Knob
    Creep -- there is no --resume flag). ``resume`` is kept only to satisfy
    the TaskManager.command_for signature; it does not change the command,
    so a "Start" click can never clobber a checkpointed run.
    """
    from evolutionai.config.serving import RUNS_ROOT
    from evolutionai.serving.tasks import TaskError

    del resume  # resume is automatic; the flag no longer exists
    descriptor = AVAILABLE_RUNS.get(run_id)
    if descriptor is None:
        raise TaskError(f"run {run_id!r} is read-only or has no launcher")
    return [
        sys.executable,
        str(descriptor["script"]),
        "--run-dir",
        str((PROJECT_ROOT / RUNS_ROOT / run_id).resolve()),
    ]


def build_app():
    """Compose the serving object graph (the layer's wiring site)."""
    from evolutionai.config.serving import RUNS_ROOT
    from evolutionai.runtime.atomic_io import atomic_write_text
    from evolutionai.serving.app import create_app
    from evolutionai.serving.broadcaster import Broadcaster
    from evolutionai.serving.commands import CommandBus
    from evolutionai.serving.paths import RUN_DESCRIPTOR_NAME
    from evolutionai.serving.tasks import TaskManager

    runs_root = PROJECT_ROOT / RUNS_ROOT
    for run_id, descriptor in AVAILABLE_RUNS.items():
        run_dir = runs_root / run_id
        atomic_write_text(
            run_dir / RUN_DESCRIPTOR_NAME,
            json.dumps(
                {
                    "run_id": run_id,
                    "label": descriptor["label"],
                    "launchable": True,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )
    return create_app(
        task_manager=TaskManager(runs_root, command_for=run_command),
        command_bus=CommandBus(runs_root),
        broadcaster=Broadcaster(runs_root),
        runs_root=runs_root,
    )


def main() -> int:
    import uvicorn
    from evolutionai.config.serving import SERVING_HOST, SERVING_PORT

    uvicorn.run(build_app(), host=SERVING_HOST, port=SERVING_PORT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
