"""The same seed produces the same bytes, in a process that shares nothing.

Checked across two subprocesses rather than two calls, because a second call in
the same interpreter can agree for reasons that do not survive a restart --
module-level caches, a shared generator, an interned ordering.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

_LANE_ROOT = pathlib.Path(__file__).resolve().parent.parent
_GENERATE = _LANE_ROOT / "code" / "generate.py"

_TINY = ["--training-scenes", "200"]


def _run(out: pathlib.Path) -> dict:
    done = subprocess.run(
        [sys.executable, str(_GENERATE), "--out", str(out), *_TINY],
        capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads((out / "manifest.json").read_text())


@pytest.mark.integration
def test_two_processes_emit_identical_bytes(tmp_path):
    first = _run(tmp_path / "first")
    second = _run(tmp_path / "second")
    assert first["files"] == second["files"], "the emitted files differ between processes"
    assert first["generator_source_sha256"] == second["generator_source_sha256"]
    for name in first["files"]:
        left = (tmp_path / "first" / name).read_bytes()
        right = (tmp_path / "second" / name).read_bytes()
        assert left == right, f"{name} differs byte for byte"


@pytest.mark.integration
def test_the_manifest_hash_matches_a_regeneration(tmp_path):
    import hashlib

    manifest = _run(tmp_path / "once")
    for name, entry in manifest["files"].items():
        path = tmp_path / "once" / name
        assert path.stat().st_size == entry["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], (
            f"{name}: the manifest hash does not describe the file beside it"
        )
