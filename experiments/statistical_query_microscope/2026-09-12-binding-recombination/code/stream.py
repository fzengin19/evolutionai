"""A corpus file, padded once, in the shape the library's loop asks for.

`TrainLoopImpl` requires `random_batch(batch_size, rng) -> (x, y)` and reads
`batch_size` off the object. That is the whole contract, so this is the whole
adapter: it owns no policy, decides nothing per step, and holds the padded
arrays rather than re-deriving them.

Tokens are stored as int16. The vocabulary is 139 and the ignore index is
-100, so int16 is exact, and 400,000 scenes at width 64 cost 100 MB instead of
400 MB.
"""

from __future__ import annotations

import json

import numpy as np

from . import corpus as C
from .padding import IGNORE, padded_example


class SceneStream:
    """The padded token arrays of one `.jsonl`, plus the records if asked."""

    CHUNK = 50_000

    def __init__(self, path, width: int, batch_size: int, keep_records: bool = False):
        xs: list[list[int]] = []
        ys: list[list[int]] = []
        blocks_x: list[np.ndarray] = []
        blocks_y: list[np.ndarray] = []
        records: list[dict] = []

        def flush() -> None:
            # 400,000 rows of 63 Python ints held at once is gigabytes of list
            # overhead for 100 MB of data, so the rows become an array every
            # CHUNK lines and the lists never grow past it.
            if xs:
                blocks_x.append(np.asarray(xs, dtype=np.int16))
                blocks_y.append(np.asarray(ys, dtype=np.int16))
                xs.clear()
                ys.clear()

        with open(path) as handle:
            for line in handle:
                record = json.loads(line)
                # The width is trimmed to the longest scene, so state the
                # bound rather than letting a longer scene fail later as a
                # ragged-array shape error.
                if len(record["tokens"]) > width:
                    raise ValueError(
                        f"a scene of {len(record['tokens'])} tokens does not "
                        f"fit width {width} in {path}")
                x, y = padded_example(record["tokens"], width)
                xs.append(x)
                ys.append(y)
                if keep_records:
                    records.append(record)
                if len(xs) >= self.CHUNK:
                    flush()
        flush()
        self.path = str(path)
        self.width = int(width)
        self.batch_size = int(batch_size)
        self.x = np.concatenate(blocks_x) if blocks_x else np.zeros((0, width - 1), np.int16)
        self.y = np.concatenate(blocks_y) if blocks_y else np.zeros((0, width - 1), np.int16)
        self.records = records if keep_records else []

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def random_batch(self, batch_size, rng):
        """With replacement, from the caller's generator. The loop owns the rng."""
        size = int(batch_size)
        index = rng.integers(0, len(self), size=size)
        return self.x[index], self.y[index]

    def ordered_batches(self, size: int):
        """Every example exactly once, in file order -- for an exact held-out loss."""
        for start in range(0, len(self), size):
            yield self.x[start:start + size], self.y[start:start + size]


def target_row(record) -> int:
    """The row of `x` whose logits predict the answer."""
    return int(record["target_position"]) - 1


def scene_agent_tokens(record) -> list[int]:
    """U-scene as vocabulary tokens, in fact order, distinct by construction."""
    return [C.agent_token(fact[0]) for fact in record["facts"]]


__all__ = ["SceneStream", "target_row", "scene_agent_tokens", "IGNORE"]
