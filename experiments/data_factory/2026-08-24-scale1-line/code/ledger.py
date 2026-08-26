"""Append-only JSONL streams, durable enough to be resumed into.

Protocol section 10. Three properties the store must have, and the reasons
they are not negotiable:

* **Append-only.** A resumed event re-probes and appends a NEW attempt rather
  than overwriting. Readers take the last attempt and the integrity report
  names every multi-attempt cell, so a resume is visible in the data instead
  of erasing its own evidence.
* **Durable before visible.** A row is written, flushed and fsynced BEFORE it
  is treated as recorded, so a crash costs at most the one in-flight
  candidate.
* **Keyed.** The durable key is
  `(tour_index, chain_index, event_index, candidate_id, horizon,
  attempt_index)`. Anything that can collide silently will eventually
  collide silently.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

#: The row fields that together identify one measurement cell.
KEY_FIELDS: tuple[str, ...] = (
    "tour_index",
    "chain_index",
    "event_index",
    "candidate_id",
    "N",
    "attempt_index",
)


@dataclass(frozen=True)
class RowKey:
    tour_index: int
    chain_index: int
    event_index: int
    candidate_id: str
    horizon: int
    attempt_index: int

    @property
    def cell(self) -> tuple[int, int, int, str, int]:
        """The cell this row is an attempt AT -- the key without the attempt."""
        return (
            self.tour_index,
            self.chain_index,
            self.event_index,
            self.candidate_id,
            self.horizon,
        )


def key_of(row: dict[str, Any]) -> RowKey:
    """Extract a row's durable key. Raises if the row cannot be keyed."""
    base = row.get("base_context") or {}
    selection = row.get("selection_context") or {}
    try:
        return RowKey(
            tour_index=int(base["tour_index"]),
            chain_index=int(base["chain_index"]),
            event_index=int(base["event_index"]),
            candidate_id=str(row["candidate_id"]),
            horizon=int(row["N"]),
            attempt_index=int(selection["attempt_index"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"row cannot be keyed: {exc}") from exc


class Ledger:
    """One append-only JSONL stream.

    Args:
        path: the stream file. Parent directories are created.
        float_digits: significant digits for stored floats. Raw per-step series
            dominate a row's size and are written at reduced precision, which
            is still beyond the precision of a bf16 training signal (protocol
            section 11). Set to None to store full precision.
        keyed: whether every row must carry the candidate key. TRUE by
            default, and the default is the guard: an unkeyable candidate row
            cannot be joined to anything and must not land silently. The
            section 6.6 rounds stream is the one caller that sets it False,
            because a round belongs to a SEGMENT and not to an event or a
            candidate -- giving it an event index and a candidate id to
            satisfy the key would be inventing two values rather than
            recording one. It carries its own indices instead.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        float_digits: int | None = 7,
        keyed: bool = True,
    ) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._float_digits = float_digits
        self._keyed = bool(keyed)

    @property
    def path(self) -> Path:
        return self._path

    def append(self, row: dict[str, Any]) -> RowKey | None:
        """Append one row, durably. Returns its key, or `None` if unkeyed."""
        row_key = key_of(row) if self._keyed else None
        payload = json.dumps(
            self._round_floats(row), ensure_ascii=False, separators=(",", ":")
        )
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(payload + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return row_key

    def read_all(self) -> Iterator[dict[str, Any]]:
        """Every row in write order, including superseded attempts."""
        if not self._path.exists():
            return iter(())
        return self._iter_rows()

    def _iter_rows(self) -> Iterator[dict[str, Any]]:
        lines = self._path.read_text(encoding="utf-8").splitlines()
        last = len(lines)
        for number, raw in enumerate(lines, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                # A torn LAST line is the signature of a kill or a power cut
                # mid-append: the bytes before it are complete rows and the
                # data is the product (H3), so losing thousands of good rows
                # to one truncated tail would be the real damage. It is
                # skipped, and `torn_tail()` reports it so a resume can see
                # what happened rather than infer it.
                if number == last:
                    return
                raise ValueError(
                    f"{self._path}:{number} is not valid JSON: {exc}"
                ) from exc

    def torn_tail(self) -> str | None:
        """The unparseable final line, if the file ends in one.

        Returns None for an intact file. A torn tail is a FACT about the run,
        not a formatting nuisance -- it says the process died mid-append.
        """
        if not self._path.exists():
            return None
        lines = self._path.read_text(encoding="utf-8").splitlines()
        while lines and not lines[-1].strip():
            lines.pop()
        if not lines:
            return None
        try:
            json.loads(lines[-1])
        except json.JSONDecodeError:
            return lines[-1]
        return None

    def truncate_torn_tail(self) -> str | None:
        """Drop a torn final line so the next append starts on a clean edge.

        Returns what was removed, or None. Only ever removes a line that
        cannot be parsed, and only ever the last one: a reader that dropped
        anything else would be silently editing collected data.
        """
        torn = self.torn_tail()
        if torn is None:
            return None
        rows = self._path.read_text(encoding="utf-8").splitlines()
        while rows and not rows[-1].strip():
            rows.pop()
        rows.pop()
        payload = "".join(line + "\n" for line in rows)
        with self._path.open("w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return torn

    def read_latest_attempts(self) -> list[dict[str, Any]]:
        """One row per cell: the LAST attempt written for it.

        Deliberately not a deduplication -- the superseded attempts stay on
        disk and `multi_attempt_cells()` reports them. A reader that silently
        collapsed them would hide exactly the resume events an integrity
        report exists to surface.
        """
        latest: dict[tuple[int, int, int, str, int], dict[str, Any]] = {}
        for row in self.read_all():
            latest[key_of(row).cell] = row
        return list(latest.values())

    def multi_attempt_cells(self) -> dict[tuple[int, int, int, str, int], list[int]]:
        """Cells written more than once, with their attempt indices."""
        seen: dict[tuple[int, int, int, str, int], list[int]] = {}
        for row in self.read_all():
            row_key = key_of(row)
            seen.setdefault(row_key.cell, []).append(row_key.attempt_index)
        return {cell: attempts for cell, attempts in seen.items() if len(attempts) > 1}

    def next_attempt_index(self, *, cell: tuple[int, int, int, str, int]) -> int:
        """The attempt index a re-probe of `cell` must use.

        Computed from what is ON DISK rather than from an in-memory counter,
        because the in-memory counter is exactly what a crash destroys.
        """
        highest = -1
        for row in self.read_all():
            row_key = key_of(row)
            if row_key.cell == cell:
                highest = max(highest, row_key.attempt_index)
        return highest + 1

    def _round_floats(self, value: Any) -> Any:
        if self._float_digits is None:
            return value
        if isinstance(value, bool):
            return value
        if isinstance(value, float):
            return float(f"%.{self._float_digits}g" % value)
        if isinstance(value, dict):
            return {key: self._round_floats(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._round_floats(item) for item in value]
        return value


def collides(rows: Iterable[dict[str, Any]]) -> list[RowKey]:
    """Full keys that appear more than once -- always a bug.

    A repeated CELL is a resume and is expected. A repeated full KEY means two
    different measurements claim to be the same attempt, and no reader can
    tell them apart.
    """
    counts: dict[RowKey, int] = {}
    for row in rows:
        row_key = key_of(row)
        counts[row_key] = counts.get(row_key, 0) + 1
    return [row_key for row_key, count in counts.items() if count > 1]
