"""The content-addressed side store (protocol section 6.2).

Small scalars and short series belong in the JSONL row, where a human can
read them and a stream reader can skip them. Everything large belongs here,
and the row keeps only a hash.

The rule this module exists to serve is section 6.1's, not a storage
preference: a high-dimensional measurement crushed to a scalar at collection
time is gone forever, because the candidate, the optimizer state and the
corpus window are all gone with it. Keeping the sample verbatim is what lets
a feature nobody has thought of yet be derived offline, which is the whole
premise of deferring the choice of prediction target.

Three properties, each load-bearing:

* **Content-addressed.** The name of an entry IS the hash of its bytes, so a
  row that references it cannot drift from what it points at, and two
  candidates that produced identical samples cost one copy.
* **Self-describing.** Every entry carries shape, dtype and a schema id
  beside the payload. A stored tensor that needs the code that wrote it in
  order to be read is a tensor with a deadline.
* **Append-only.** An entry is written once. Rewriting one would silently
  change the meaning of every row already referencing it.

One consequence of naming entries by their PAYLOAD bytes: two writers storing
identical payloads under different `schema_id`s share one entry, and the
envelope on disk keeps the FIRST writer's metadata. The reference a row
carries is therefore authoritative for `schema_id`, `shape` and `dtype`; the
envelope's copy is advisory, present so an entry can be read at all without
the row that points at it. A reader reconciling the two should believe the
row.

What does NOT go here: the base model. It is referenced by a shared
checkpoint hash and never copied per candidate -- that distinction is the
whole difference between this store and the whole-model candidate
checkpoints section 11 rejected, which were 75-90 MB each and duplicated a
base that never changed.

Payloads come in two encodings and every entry declares which one it is in its
`dtype`. Ordinary payloads are nested JSON. Float32 matrices -- the activation
samples of section 6.3 -- are packed binary inside base64, because a float
printed as text costs about three times the four bytes it is: measured on a
256x192 sample, nested lists compress to 443 KB and base64 to 196 KB. The
JSON-not-torch argument survives the change intact, which is the point of
choosing base64 over a tensor format: `base64` and `struct` are standard
library, so the reader ten months from now still needs nothing installed.
"""
from __future__ import annotations

import base64
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .data_identity import canonical_bytes, digest_bytes

#: Bumped when the ON-DISK layout changes, never for a payload's own meaning.
STORE_FORMAT_VERSION = 1

#: The dtype an entry carries when its payload is a float32 matrix packed as
#: base64 rather than as nested JSON lists. Declared in the entry, so a reader
#: never has to guess which of the two encodings it is holding.
FLOAT32_MATRIX_DTYPE = "float32_base64"

#: How many hex characters of the digest name an entry. Full-length names make
#: directory listings unreadable and buy nothing: 32 hex characters is 128
#: bits, and this store will hold millions of entries, not 2^64.
_NAME_LENGTH = 32


@dataclass(frozen=True)
class StoredRef:
    """What a row carries in place of the payload.

    Everything needed to find the entry, know what it is, and check that it is
    what was meant -- without opening it.
    """

    digest: str
    schema_id: str
    shape: tuple[int, ...]
    dtype: str
    byte_length: int

    def as_row_value(self) -> dict[str, Any]:
        return {
            "digest": self.digest,
            "schema_id": self.schema_id,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "byte_length": int(self.byte_length),
        }


class SideStore:
    """Writes and reads the entries a row references by hash.

    Args:
        root: the store directory. Created on first write, not on
            construction, so building one to read from cannot accidentally
            create an empty store somewhere wrong.
    """

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    def put(
        self,
        payload: Any,
        *,
        schema_id: str,
        shape: tuple[int, ...] | list[int] | None = None,
        dtype: str = "float64",
    ) -> StoredRef:
        """Store one payload and return the reference a row should carry.

        The payload is serialized as JSON and compressed. JSON rather than a
        binary tensor format for a deliberate reason: this store outlives the
        library version that wrote it, and a reader ten months from now should
        not need a matching torch to answer what a block did on step four.
        Compression makes the size difference academic for the samples that go
        here, which are small by construction -- a full activation tensor per
        step was rejected in section 6.1 and is not what this is for.

        Writing the same payload twice is a no-op that returns the same
        reference, which is what content-addressing buys.
        """
        # Canonical encoding comes from ONE place. Two modules independently
        # implementing "sorted-keys JSON, then sha256" is two places for it to
        # drift, and a drift would silently split one artifact into two
        # identities -- or worse, merge two into one.
        raw = canonical_bytes(payload)
        digest = digest_bytes(raw)[:_NAME_LENGTH]
        resolved_shape = tuple(int(v) for v in (shape if shape is not None else _shape_of(payload)))
        ref = StoredRef(
            digest=digest,
            schema_id=str(schema_id),
            shape=resolved_shape,
            dtype=str(dtype),
            byte_length=len(raw),
        )
        path = self._path_for(digest)
        if path.exists():
            # Already stored. Append-only means the bytes cannot have changed:
            # the name IS the hash of them.
            return ref
        path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "store_format_version": STORE_FORMAT_VERSION,
            "schema_id": ref.schema_id,
            "shape": list(ref.shape),
            "dtype": ref.dtype,
            "digest": digest,
            "payload": payload,
        }
        blob = zlib.compress(
            json.dumps(envelope, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        # Written to a temporary name and renamed, so a reader never sees a
        # half-written entry under a name that promises complete bytes.
        staging = path.with_suffix(".partial")
        staging.write_bytes(blob)
        staging.replace(path)
        return ref

    def put_matrix(
        self, rows: Any, *, schema_id: str
    ) -> StoredRef:
        """Store a 2-D float32 matrix, packed rather than printed.

        The rows must all be the same length. A ragged sample is refused
        rather than padded: padding would put invented numbers into an
        activation matrix, and nothing downstream could tell them from
        measured ones.
        """
        payload, shape = _pack_float32_matrix(rows)
        return self.put(
            payload, schema_id=schema_id, shape=shape, dtype=FLOAT32_MATRIX_DTYPE
        )

    def get_matrix(self, ref: StoredRef | Mapping[str, Any]) -> list[list[float]]:
        """Read a matrix stored by `put_matrix` back as nested lists.

        Refuses a reference whose dtype is not the packed one instead of
        guessing at the encoding: a wrong guess here returns numbers, and
        numbers that are wrong in a plausible way are the worst failure this
        store can have.
        """
        dtype = ref.dtype if isinstance(ref, StoredRef) else str(ref.get("dtype", ""))
        if dtype != FLOAT32_MATRIX_DTYPE:
            raise ValueError(
                f"entry dtype is {dtype!r}, not {FLOAT32_MATRIX_DTYPE!r}; use "
                "`get` for a JSON payload"
            )
        return _unpack_float32_matrix(self.get(ref))

    def get(self, ref: StoredRef | Mapping[str, Any]) -> Any:
        """Read one payload back, verifying it is what the reference promised.

        The verification is not ceremony: a row whose reference silently
        resolves to different bytes than it was written against would produce
        analysis that is wrong in a way nothing else could detect.
        """
        digest = ref.digest if isinstance(ref, StoredRef) else str(ref["digest"])
        path = self._path_for(digest)
        if not path.exists():
            raise FileNotFoundError(
                f"the store holds no entry {digest!r}; a row references bytes "
                "that are not here"
            )
        envelope = json.loads(zlib.decompress(path.read_bytes()).decode("utf-8"))
        payload = envelope["payload"]
        actual = digest_bytes(canonical_bytes(payload))[:_NAME_LENGTH]
        if actual != digest:
            raise ValueError(
                f"entry {digest!r} hashes to {actual!r}: the bytes on disk are "
                "not the bytes the row was written against"
            )
        return payload

    def _path_for(self, digest: str) -> Path:
        # Two levels of fan-out: a flat directory of millions of entries is
        # slow to list and slow to stat on every filesystem this will meet.
        return self._root / digest[:2] / digest[2:4] / f"{digest}.json.z"


def _shape_of(payload: Any) -> tuple[int, ...]:
    """The shape of a nested list, for payloads that did not declare one."""
    shape: list[int] = []
    current = payload
    while isinstance(current, (list, tuple)):
        shape.append(len(current))
        if not current:
            break
        current = current[0]
    return tuple(shape)


def _pack_float32_matrix(rows: Any) -> tuple[dict[str, Any], tuple[int, int]]:
    """Nested sequences to a base64 payload plus its shape.

    The width travels INSIDE the payload, not only in the entry's `shape`.
    The store hashes payloads, so a width carried in the payload is a width
    that cannot drift from the bytes it describes -- and it means one packed
    matrix can be un-packed by a reader holding nothing but the entry.
    """
    materialized = [[float(value) for value in row] for row in rows]
    if not materialized:
        return {"encoding": "float32_le", "width": 0, "base64": ""}, (0, 0)
    width = len(materialized[0])
    for index, row in enumerate(materialized):
        if len(row) != width:
            raise ValueError(
                f"row {index} has width {len(row)}, not {width}: an activation "
                "sample must be rectangular"
            )
    flat = [value for row in materialized for value in row]
    packed = struct.pack(f"<{len(flat)}f", *flat)
    return (
        {
            "encoding": "float32_le",
            "width": width,
            "base64": base64.b64encode(packed).decode("ascii"),
        },
        (len(materialized), width),
    )


def _unpack_float32_matrix(payload: Mapping[str, Any]) -> list[list[float]]:
    encoded = str(payload["base64"])
    width = int(payload["width"])
    if not encoded or width == 0:
        return []
    raw = base64.b64decode(encoded)
    flat = list(struct.unpack(f"<{len(raw) // 4}f", raw))
    return [flat[start : start + width] for start in range(0, len(flat), width)]
