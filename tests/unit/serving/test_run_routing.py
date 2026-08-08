"""Serving composition-root routing for launchable and read-only runs."""

from __future__ import annotations

from pathlib import Path

import pytest
from evolutionai.serving.tasks import TaskError
from scripts.serve import DYNAMIC_EXIT_RUN_ID, PROJECT_ROOT, run_command


def test_dynamic_exit_route_uses_isolated_experiment_runner() -> None:
    command = run_command(DYNAMIC_EXIT_RUN_ID, resume=False)
    assert (
        Path(command[1]).resolve()
        == (
            PROJECT_ROOT
            / "experiments"
            / "dynamic_exit"
            / "2026-07-09-from-scratch-coadapt"
            / "code"
            / "runner.py"
        ).resolve()
    )
    assert command[2] == "--run-dir"
    assert Path(command[3]).resolve() == (PROJECT_ROOT / "runs" / DYNAMIC_EXIT_RUN_ID).resolve()


def test_historical_backup_is_read_only() -> None:
    with pytest.raises(TaskError, match="read-only"):
        run_command("base/main-backup-57m-5b-train", resume=False)


def test_dashboard_contains_dynamic_exit_readouts() -> None:
    html = (PROJECT_ROOT / "evolutionai" / "serving" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    script = (PROJECT_ROOT / "evolutionai" / "serving" / "static" / "app.js").read_text(
        encoding="utf-8"
    )
    assert 'id="exit-gate-a"' in html
    assert 'id="exit-gate-b"' in html
    assert 'id="exit-control-delta"' in html
    assert 'k === "dynamic_exit"' in script
