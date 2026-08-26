"""What data a row was measured on (pre-registration section 9.7).

A seed says how a batch was COMPUTED. It says nothing about what was read.
`ProbeRegion.batch` is a pure function of `(seed, batch_size, region)` today,
so the seed is sufficient today -- and it stops being sufficient the moment
the RNG path, the region arithmetic or the token file changes. Nothing stored
would reveal that it had: every row would still carry a seed, every seed would
still look reproducible, and the batches would be different.

This module records the other half: which bytes were on disk.

The one expensive number here is the corpus digest, and its cost is stated so
that nobody softens it quietly. The training file is roughly 40 GB, so a full
sha256 is minutes of sequential read. Section 9.7 pins it at ONCE PER TOUR,
cached, which is negligible against a tour's compute -- per event it would be
absurd and per probe it would dominate the measurement it was describing.

A sampled or length-only fingerprint was rejected: it cannot distinguish a
corpus regenerated to the same length, which is precisely the confusion the
field exists to prevent.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Mapping

#: Read size for digesting a large file. Large enough that syscall overhead is
#: irrelevant, small enough not to matter to memory.
_CHUNK_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class FileIdentity:
    """One file, identified by content rather than by name.

    `byte_length` and `modified_at` are carried alongside the digest not as a
    substitute for it but as the CACHE KEY: they are what lets a tour skip
    re-reading forty gigabytes it already digested, and they are recorded so
    that decision is auditable rather than invisible.
    """

    path: str
    digest: str
    byte_length: int
    modified_at: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def digest_file(path: Path | str) -> FileIdentity:
    """Full sha256 of a file. Reads every byte; see the module docstring."""
    resolved = Path(path).resolve()
    stat = resolved.stat()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return FileIdentity(
        path=str(resolved),
        digest=digest.hexdigest(),
        byte_length=int(stat.st_size),
        modified_at=float(stat.st_mtime),
    )


class IdentityCache:
    """Digests computed once and reused, keyed on what cheaply identifies a file.

    The cache is per-tour by construction: it holds no state on disk, so a new
    tour builds a new one and re-reads. That is the intended cost, not an
    oversight -- a tour is exactly the scope over which the corpus is asserted
    not to have changed.

    A file whose length or mtime moved is re-digested rather than trusted. The
    cheap key decides whether to LOOK; it never decides what the answer is.

    The one case this cannot see: a rewrite to the SAME length within the
    filesystem's mtime granularity would be served from cache. That is
    accepted rather than defended against, and the reason is the scope -- the
    cache lives for one tour, and a corpus rewritten mid-tour violates an
    assumption the whole tour rests on, not just this cache. Defending here
    would mean re-reading forty gigabytes per lookup to catch a case that
    invalidates the run anyway.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[str, int, float], FileIdentity] = {}

    def identify(self, path: Path | str) -> FileIdentity:
        resolved = Path(path).resolve()
        stat = resolved.stat()
        key = (str(resolved), int(stat.st_size), float(stat.st_mtime))
        cached = self._entries.get(key)
        if cached is not None:
            return cached
        identity = digest_file(resolved)
        self._entries[key] = identity
        return identity

    def __len__(self) -> int:
        return len(self._entries)


@dataclass(frozen=True)
class BatchGeometry:
    """The shape of what one step consumed.

    Cheap to read and impossible to reconstruct later: a row that records a
    loss without the token count behind it cannot be checked against the
    number it was given, and two candidates measured at different geometries
    are not comparable at all.
    """

    batch_size: int
    micro_batches: int
    seq_len: int
    tokens_per_step: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def data_identity_block(
    *,
    corpus: FileIdentity,
    tokenizer: FileIdentity | None,
    vocabulary_size: int,
    geometry: BatchGeometry,
    pair_sets: Mapping[str, FileIdentity] | None = None,
) -> dict[str, Any]:
    """The block a row carries about the data behind it.

    `tokenizer` is optional and its absence is RECORDED rather than defaulted:
    a corpus of token ids is meaningless without knowing what produced them,
    so "we did not record which tokenizer" is a real gap and must read as one.
    """
    return {
        "corpus": corpus.as_dict(),
        "tokenizer": tokenizer.as_dict() if tokenizer is not None else None,
        "tokenizer_reason": (
            "" if tokenizer is not None else "no tokenizer artifact was supplied"
        ),
        "vocabulary_size": int(vocabulary_size),
        "geometry": geometry.as_dict(),
        "pair_sets": {
            name: identity.as_dict() for name, identity in (pair_sets or {}).items()
        },
    }


def digest_bytes(payload: bytes) -> str:
    """sha256 of an in-memory payload, for artifacts that are not files."""
    return hashlib.sha256(payload).hexdigest()


def canonical_bytes(payload: Any) -> bytes:
    """One artifact, one byte sequence, regardless of how it was built.

    The single definition of canonical encoding in this line. The side store
    names its entries by the digest of these bytes, so a second implementation
    of "sorted-keys JSON" elsewhere would be a way for one artifact to acquire
    two identities -- or for two to collide into one.
    """
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def digest_json(payload: Any) -> str:
    """sha256 of a JSON-serializable value, canonically encoded."""
    return digest_bytes(canonical_bytes(payload))
