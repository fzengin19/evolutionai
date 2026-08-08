"""Fingerprint-based resolver for immutable reference assets.

The operator may relocate the frozen run directory for safety. The manifest's
fingerprint remains authoritative, so a stale historical path is repaired by
searching under runs/base and accepting only a size-and-SHA match.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

DEFAULT_MANIFEST = (
    Path(__file__).resolve().parent.parent
    / "results/reference_assets_manifest.json"
)
_RESOLUTION_CACHE: dict[tuple[str, str, str], Path] = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_reference_checkpoint(
    *,
    manifest_path: Path | str = DEFAULT_MANIFEST,
    repo_root: Path | str = Path("."),
    checkpoint_name: str = "ckpt_step_0000157204.pt",
) -> Path:
    manifest_path = Path(manifest_path)
    repo_root = Path(repo_root)
    cache_key = (
        str(manifest_path.resolve()),
        str(repo_root.resolve()),
        checkpoint_name,
    )
    cached = _RESOLUTION_CACHE.get(cache_key)
    if cached is not None and cached.is_file():
        return cached
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        expected = manifest["reference_checkpoints"][checkpoint_name]
    except KeyError as exc:
        raise ValueError(f"reference manifest has no checkpoint {checkpoint_name!r}") from exc

    expected_size = int(expected["size_bytes"])
    expected_sha = str(expected["sha256"])
    declared = repo_root / expected["path"]
    candidates = [declared] if declared.is_file() else []
    if not candidates:
        pattern = f"runs/base/*/checkpoints/{checkpoint_name}"
        candidates = sorted(repo_root.glob(pattern))

    matches = [
        path for path in candidates
        if path.is_file()
        and path.stat().st_size == expected_size
        and _sha256(path) == expected_sha
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one fingerprint match for {checkpoint_name}, "
            f"found {len(matches)} under {repo_root / 'runs/base'}")
    _RESOLUTION_CACHE[cache_key] = matches[0]
    return matches[0]
