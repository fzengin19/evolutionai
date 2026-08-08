"""Path-traversal guard tests (Faz 12 acceptance)."""

from __future__ import annotations

from pathlib import Path

import pytest
from evolutionai.serving.paths import (
    RUN_DESCRIPTOR_NAME,
    RunPathError,
    list_run_ids,
    safe_run_dir,
)


def test_nested_run_id_resolves_inside_root(tmp_path: Path) -> None:
    resolved = safe_run_dir(tmp_path, "base/main")
    assert resolved == (tmp_path / "base" / "main").resolve()


@pytest.mark.parametrize(
    "bad",
    [
        "../outside",
        "a/../../outside",
        "/etc/passwd",
        "",
        " base/main",
        "base/main ",
    ],
)
def test_traversal_and_absolute_rejected(tmp_path: Path, bad: str) -> None:
    with pytest.raises(RunPathError):
        safe_run_dir(tmp_path, bad)


def test_symlink_escape_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "runs"
    root.mkdir()
    (root / "sneaky").symlink_to(outside, target_is_directory=True)
    with pytest.raises(RunPathError):
        safe_run_dir(root, "sneaky")


def test_list_run_ids_finds_markers(tmp_path: Path) -> None:
    (tmp_path / "base" / "main").mkdir(parents=True)
    (tmp_path / "base" / "main" / "telemetry.jsonl").write_text(
        "{}\n",
        encoding="utf-8",
    )
    (tmp_path / "probe").mkdir()
    (tmp_path / "probe" / "task.json").write_text("{}", encoding="utf-8")
    (tmp_path / "old" / "checkpoints").mkdir(parents=True)
    (tmp_path / "ready").mkdir()
    (tmp_path / "ready" / RUN_DESCRIPTOR_NAME).write_text("{}", encoding="utf-8")
    (tmp_path / "unrelated").mkdir()
    assert list_run_ids(tmp_path) == ["base/main", "old", "probe", "ready"]


def test_list_run_ids_empty_root(tmp_path: Path) -> None:
    assert list_run_ids(tmp_path / "missing") == []
