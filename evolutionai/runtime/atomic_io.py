"""Crash-safe atomic file writes (audit fix-forward, task 3).

The durability chain that makes a write survive a crash / power loss:

  temp file -> write -> flush -> os.fsync(FILE) -> os.replace -> fsync(PARENT DIR)

The parent-directory fsync is the step every call site was missing: ``os.replace``
is atomic, but the *rename* itself (a directory-entry change) is not durable until
the containing directory is fsynced -- after a crash the file content can be on
disk while the rename that made it visible is not, leaving the old (or no) file.
Directory fsync is best-effort: platforms that reject it (e.g. Windows) are a no-op,
never an error.

Lives in ``runtime`` (layer 1) so training / data / orchestration / serving can all
depend on ONE implementation instead of each hand-rolling a partial version.
"""
from __future__ import annotations

import contextlib
import itertools
import os
from collections.abc import Iterator
from pathlib import Path
from typing import IO

__all__ = ["atomic_write", "atomic_write_bytes", "atomic_write_text", "fsync_dir"]

# Monotonic per-process counter for unique temp names (see atomic_write).
_TMP_COUNTER = itertools.count()


def fsync_dir(directory: str | os.PathLike[str]) -> None:
    """fsync a directory so a rename into it is durable. Best-effort: silently
    skipped on platforms / filesystems that do not support directory fds."""
    try:
        fd = os.open(os.fspath(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextlib.contextmanager
def atomic_write(
    path: str | os.PathLike[str], *, mode: str = "wb", encoding: str | None = None
) -> Iterator[IO]:
    """Context manager yielding a handle to a TEMP file that is atomically promoted
    to ``path`` on clean exit (temp -> flush -> fsync -> replace -> dir fsync). On
    any exception the temp file is removed and ``path`` is left untouched, so a good
    previous version is never corrupted by a failed write.

    Use for handle-based serializers: ``with atomic_write(p) as fh: torch.save(x, fh)``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # UNIQUE temp per writer (pid + monotonic counter), NOT a fixed ``name.tmp``:
    # two concurrent writers to the same path would otherwise share one temp file and
    # corrupt each other's write / race the os.replace. The unique name isolates them;
    # each still does its own fsync + atomic replace, so last-writer-wins cleanly.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{next(_TMP_COUNTER)}.tmp")
    fh = open(tmp, mode, encoding=encoding)
    try:
        yield fh
        fh.flush()
        os.fsync(fh.fileno())
    except BaseException:
        fh.close()
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    else:
        fh.close()
        os.replace(tmp, path)
        fsync_dir(path.parent)


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Atomically write ``data`` bytes to ``path`` (full durability chain)."""
    with atomic_write(path, mode="wb") as fh:
        fh.write(data)


def atomic_write_text(
    path: str | os.PathLike[str], text: str, *, encoding: str = "utf-8"
) -> None:
    """Atomically write ``text`` to ``path`` (full durability chain)."""
    with atomic_write(path, mode="w", encoding=encoding) as fh:
        fh.write(text)
