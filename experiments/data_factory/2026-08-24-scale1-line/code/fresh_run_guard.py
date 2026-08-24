"""Refuse to start a tour on top of another tour's artifacts.

Protocol section 2.5. Worth being precise about WHO enforces this, because the
plan originally got it wrong: the growth engine does NOT refuse a dirty
directory. That check lived in a previous campaign's launcher, not in the
engine, so this line does not inherit it for free and builds its own.

The guard runs BEFORE any GPU work begins. A tour that started in a directory
holding another tour's round log would interleave two chains in one stream,
and no downstream reader could separate them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: The artifacts whose presence means a directory already belongs to a run.
#: Named for what this line writes; the list is the same shape the previous
#: launcher used, because the failure it prevents is the same one.
CLOSED_ARTIFACTS: tuple[str, ...] = (
    "round_log.jsonl",
    "event_log.jsonl",
    "checkpoints",
    "checkpoint_manifest.json",
    "base_snapshot.pt",
    "run_state.json",
    "status.json",
    "telemetry.jsonl",
    "results",
)


class DirtyRunDirectory(RuntimeError):
    """The target directory already holds a run's artifacts."""


@dataclass(frozen=True)
class GuardReport:
    directory: Path
    found: tuple[str, ...]
    clean: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "directory": str(self.directory),
            "found_artifacts": list(self.found),
            "clean": self.clean,
        }


def inspect(directory: Path | str) -> GuardReport:
    """What a directory already holds. Does not raise -- see `require_fresh`."""
    path = Path(directory)
    if not path.exists():
        return GuardReport(directory=path, found=(), clean=True)
    found = tuple(name for name in CLOSED_ARTIFACTS if (path / name).exists())
    return GuardReport(directory=path, found=found, clean=not found)


def require_fresh(directory: Path | str) -> GuardReport:
    """Raise unless the directory is safe to start a fresh tour in.

    Refuses BEFORE any GPU work. Resuming a tour is a different entry point
    with a different guard: it REQUIRES the artifacts this one forbids.
    """
    report = inspect(directory)
    if not report.clean:
        raise DirtyRunDirectory(
            f"{report.directory} already holds run artifacts "
            f"({', '.join(report.found)}). Each tour gets its own fresh "
            "directory; starting here would interleave two chains in one "
            "stream and no reader could separate them afterwards."
        )
    return report


def require_resumable(directory: Path | str) -> GuardReport:
    """The mirror image: a resume needs the artifacts a fresh start forbids."""
    report = inspect(directory)
    if report.clean:
        raise DirtyRunDirectory(
            f"{report.directory} holds no run artifacts, so there is nothing "
            "to resume. Use the fresh-tour entry point instead."
        )
    return report
