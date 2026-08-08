"""Data artifact manifest: pins WHICH corpus a run trains on (base plan Phase 1).

"Which data did we train on?" must never bite again: the manifest lives
next to the corpus (``manifest.json``), records the tokenizer + corpus
artifacts by digest, and the base-run launcher REFUSES to start when the
manifest is missing or any digest mismatches. It describes ONLY the
new-tokenizer corpus; no old-project artifact is in scope.

Digest schemes (recorded per file, so verification replays exactly what
was recorded):

- ``sha256``          -- full-file hash (small files, e.g. the tokenizer
                         model).
- ``chunked-sha256``  -- size + sha256 over the first/middle/last 64 MiB
                         (multi-GB token bins, where a full pass at every
                         launch is too slow; the size is part of the
                         digest input, so truncation is caught).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

__all__ = ["MANIFEST_NAME", "ManifestError", "file_digest", "write_manifest", "verify_manifest"]

MANIFEST_NAME = "manifest.json"

_CHUNK_BYTES = 64 * 1024 * 1024
# Files at or below this size get a full sha256; larger ones are chunked.
_FULL_HASH_LIMIT = 3 * _CHUNK_BYTES


class ManifestError(RuntimeError):
    """Missing / unreadable / mismatching data manifest."""


def _chunked_sha256(path: Path, size: int) -> str:
    h = hashlib.sha256()
    h.update(str(size).encode("ascii"))
    with path.open("rb") as fh:
        for offset in (0, max(0, size // 2 - _CHUNK_BYTES // 2), max(0, size - _CHUNK_BYTES)):
            fh.seek(offset)
            h.update(fh.read(_CHUNK_BYTES))
    return h.hexdigest()


def _full_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK_BYTES), b""):
            h.update(block)
    return h.hexdigest()


def file_digest(path: Path) -> dict[str, Any]:
    """Digest record for ``path``: scheme + size + hex digest."""
    path = Path(path)
    size = path.stat().st_size
    if size <= _FULL_HASH_LIMIT:
        return {"scheme": "sha256", "size": size, "digest": _full_sha256(path)}
    return {"scheme": "chunked-sha256", "size": size, "digest": _chunked_sha256(path, size)}


def _verify_digest(path: Path, record: dict[str, Any]) -> None:
    if not path.exists():
        raise ManifestError(f"manifest names a missing file: {path}")
    size = path.stat().st_size
    if int(record["size"]) != size:
        raise ManifestError(
            f"size mismatch for {path.name}: manifest {record['size']}, on disk {size}"
        )
    scheme = record["scheme"]
    if scheme == "sha256":
        digest = _full_sha256(path)
    elif scheme == "chunked-sha256":
        digest = _chunked_sha256(path, size)
    else:
        raise ManifestError(f"unknown digest scheme {scheme!r} for {path.name}")
    if digest != record["digest"]:
        raise ManifestError(
            f"digest mismatch for {path.name} ({scheme}): the corpus on disk is "
            "NOT the one the manifest pins -- refusing to train on unknown data"
        )


def write_manifest(
    data_dir: Path,
    *,
    files: dict[str, Path],
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write ``manifest.json`` into ``data_dir`` pinning ``files`` by digest.

    ``files`` maps a logical name (``train_bin`` / ``dev_bin`` /
    ``tokenizer_model``) to the artifact path; ``meta`` carries free-form
    provenance (sources, build command, token counts).
    """
    data_dir = Path(data_dir)

    def _rel(p: Path) -> str:
        # Store the path RELATIVE to the manifest's directory so files in
        # sub-directories (e.g. tokenizer_assets/tokenizer.model) resolve
        # at verification time.
        try:
            return str(Path(p).resolve().relative_to(data_dir.resolve()))
        except ValueError as exc:
            raise ManifestError(
                f"manifest file {p} lies outside {data_dir}; the manifest "
                "pins only artifacts under the corpus directory"
            ) from exc

    payload: dict[str, Any] = {
        "created_unix": int(time.time()),
        "meta": dict(meta or {}),
        "files": {
            name: {"path": _rel(Path(p)), **file_digest(Path(p))}
            for name, p in files.items()
        },
    }
    out = data_dir / MANIFEST_NAME
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return out


def verify_manifest(data_dir: Path) -> dict[str, Any]:
    """Load + verify the manifest in ``data_dir``; raise ``ManifestError`` on ANY problem.

    Returns the parsed manifest on success so the caller can copy it into
    the run directory (the run's own audit record).
    """
    data_dir = Path(data_dir)
    manifest_path = data_dir / MANIFEST_NAME
    if not manifest_path.exists():
        raise ManifestError(
            f"no {MANIFEST_NAME} in {data_dir} -- the base run refuses to start "
            "on unpinned data (base plan Phase 1: run the data pre-flight first)"
        )
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"unreadable manifest {manifest_path}: {exc}") from exc
    files = payload.get("files")
    if not isinstance(files, dict) or not files:
        raise ManifestError(f"manifest {manifest_path} pins no files")
    for name, record in files.items():
        _verify_digest(data_dir / record["path"], record)
    return payload
