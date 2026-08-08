"""CommandBus + Broadcaster unit tests (faz11-12 plan D-B/D-C)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from evolutionai.serving.broadcaster import Broadcaster
from evolutionai.serving.commands import CommandBus

import evolutionai.serving.commands as commands_module


def test_command_bus_writes_and_clears_stop(tmp_path: Path) -> None:
    bus = CommandBus(tmp_path)
    (tmp_path / "base" / "main").mkdir(parents=True)
    result = bus.request_stop("base/main")
    assert result["already_requested"] is False
    assert (tmp_path / "base" / "main" / "STOP").exists()
    assert bus.stop_requested("base/main") is True
    # Idempotent.
    assert bus.request_stop("base/main")["already_requested"] is True
    assert bus.clear_stop("base/main") is True
    assert bus.stop_requested("base/main") is False


def test_command_bus_imports_no_torch() -> None:
    """Master plan D5: the command channel must be incapable of
    touching the model -- mechanically, it never imports torch."""
    source = Path(commands_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported


def _write_events(path: Path, events: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for event in events:
            fh.write(json.dumps(event) + "\n")


def test_broadcaster_reads_and_pages(tmp_path: Path) -> None:
    telemetry = tmp_path / "base" / "main" / "telemetry.jsonl"
    _write_events(telemetry, [{"event": "step", "step": i} for i in range(5)])
    caster = Broadcaster(tmp_path)
    page = caster.read("base/main", after_line=0, limit=3)
    assert [e["step"] for e in page["events"]] == [0, 1, 2]
    assert page["next_line"] == 3
    assert page["eof"] is False
    page2 = caster.read("base/main", after_line=page["next_line"])
    assert [e["step"] for e in page2["events"]] == [3, 4]
    assert page2["eof"] is True
    # Follow: new lines appear after the previous offset.
    _write_events(telemetry, [{"event": "step", "step": 5}])
    page3 = caster.read("base/main", after_line=page2["next_line"])
    assert [e["step"] for e in page3["events"]] == [5]


def test_broadcaster_skips_torn_tail_line(tmp_path: Path) -> None:
    telemetry = tmp_path / "r" / "telemetry.jsonl"
    _write_events(telemetry, [{"event": "step", "step": 0}])
    with telemetry.open("a", encoding="utf-8") as fh:
        fh.write('{"event": "step", "st')  # torn mid-append
    caster = Broadcaster(tmp_path)
    page = caster.read("r")
    assert len(page["events"]) == 1
    assert page["next_line"] == 1
    # Once the writer completes the line it is picked up.
    with telemetry.open("a", encoding="utf-8") as fh:
        fh.write('ep": 1}\n')
    page2 = caster.read("r", after_line=page["next_line"])
    assert [e["step"] for e in page2["events"]] == [1]


def test_broadcaster_missing_file_is_empty(tmp_path: Path) -> None:
    caster = Broadcaster(tmp_path)
    (tmp_path / "r").mkdir()
    page = caster.read("r")
    assert page["events"] == []
    assert page["next_line"] == 0
    assert page["eof"] is True


def test_broadcaster_skips_malformed_line_but_advances(
    tmp_path: Path,
) -> None:
    telemetry = tmp_path / "r" / "telemetry.jsonl"
    telemetry.parent.mkdir(parents=True)
    telemetry.write_text(
        '{"event": "a"}\nNOT-JSON\n{"event": "b"}\n', encoding="utf-8",
    )
    caster = Broadcaster(tmp_path)
    page = caster.read("r")
    assert [e["event"] for e in page["events"]] == ["a", "b"]
    assert page["next_line"] == 3


def test_broadcaster_byte_offset_fast_path_parity(tmp_path: Path) -> None:
    """Audit fix-forward (task 5): a following client that passes back next_byte gets
    the SAME events as the legacy line-only continuation (byte-offset seek is a pure
    optimization), and the paged pieces reconstruct the whole file."""
    telemetry = tmp_path / "r" / "telemetry.jsonl"
    _write_events(telemetry, [{"event": "step", "step": i} for i in range(6)])
    caster = Broadcaster(tmp_path)

    full = caster.read("r", after_line=0)
    assert len(full["events"]) == 6
    assert full["next_byte"] > 0

    first = caster.read("r", after_line=0, limit=2)
    # Fast-path continuation (with byte offset) == legacy continuation (line only).
    fast = caster.read("r", after_line=first["next_line"], after_byte=first["next_byte"])
    legacy = caster.read("r", after_line=first["next_line"])
    assert fast["events"] == legacy["events"]
    assert first["events"] + fast["events"] == full["events"]

    # Appending new lines: a byte-offset read returns ONLY the appended events.
    _write_events(telemetry, [{"event": "step", "step": 6}])   # _write_events appends
    tail = caster.read("r", after_line=full["next_line"], after_byte=full["next_byte"])
    assert tail["events"] == [{"event": "step", "step": 6}]
