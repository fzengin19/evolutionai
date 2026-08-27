"""Measurements become durable before the row is sealed (protocol section 6.7).

Section 9.6 states the rule and the arithmetic behind it: an N3000 probe that
dies at step 2900 loses 2900 steps of measurement that cost real GPU time and
can never be re-measured, because the candidate, the optimizer state and the
corpus window are gone with it. An incomplete probe still never enters
ranking and `probe_status` still says what happened -- but under H3 the data
is the product and under H4 a failure is a record, so the raw data survives.

Two pieces, and the split matters:

* the JOURNAL is an append-only manifest, one line per flush, carrying the
  probe's identity, the chunk index, the step range and the digest;
* the CHUNK is the payload, in the section 6.2 store, which is where "hashed"
  comes from for free.

Without the manifest, recovering the chunks of a probe whose row was never
written means walking the entire store. With it, it means reading one file.

Every chunk carries its own identity. An orphan chunk is the evidence of a
probe whose row does not exist, and one that cannot say whose it is cannot be
recovered at all.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .preregistration import CHUNK_STEPS
from .row_contract import STEP_ALIGNED_SERIES, MeasurementStatus

#: What the store files chunks under.
CHUNK_SCHEMA_ID = "probe/step_chunk"


class ChunkJournal:
    """Flushes a probe's series to durable storage as it runs.

    Args:
        candidate_id: whose probe this is. Written INTO every chunk, not only
            into the manifest, because a chunk that outlives its manifest must
            still be attributable.
        horizon: the probe's horizon.
        crn_seed: the seed the probe drew with, so a recovered chunk can be
            placed in the experiment it came from.
        store: the section 6.2 store. Without one nothing can be made durable
            and the seal says so with a reason.
        manifest: an UNKEYED ledger. A chunk belongs to a probe, not to a
            candidate-horizon row -- the row it would key to may never exist,
            which is the case this whole module is for.
        chunk_steps: pre-registered, see `preregistration.CHUNK_STEPS`. An
            argument only so tests can use a short one; production passes
            nothing and gets the pinned value.
    """

    def __init__(
        self,
        *,
        candidate_id: str,
        horizon: int,
        crn_seed: int,
        store: Any = None,
        manifest: Any = None,
        chunk_steps: int = CHUNK_STEPS,
    ) -> None:
        self._candidate_id = str(candidate_id)
        self._horizon = int(horizon)
        self._crn_seed = int(crn_seed)
        self._store = store
        self._manifest = manifest
        self._chunk_steps = int(chunk_steps)
        self._flushed_through = 0
        self._chunks: list[dict[str, Any]] = []
        self._failures: list[str] = []

    @property
    def chunks(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._chunks)

    def observe(self, series: Any, step_count: int) -> None:
        """Called once per step. Flushes when a whole chunk has accumulated.

        Cheap on the steps that are not boundaries -- one comparison -- which
        is what lets it live in the per-step path.
        """
        if int(step_count) - self._flushed_through < self._chunk_steps:
            return
        self._flush(series, int(step_count))

    def flush_tail(self, series: Any, step_count: int) -> None:
        """Write whatever has not been flushed yet.

        Called from the runner's `finally`, so a clean death loses nothing.
        Without it the worst-case claim of section 6.7 would be false: an
        exception would still discard every step since the last boundary.
        """
        if int(step_count) > self._flushed_through:
            self._flush(series, int(step_count))

    def seal(self, step_count: int) -> dict[str, Any]:
        """What the row carries: the ordered chunks and what they cover.

        The row cannot prove byte equality -- it cannot reach the store -- so
        it proves what it can: the ranges are ordered, contiguous, and cover
        the probe exactly. The concatenation check belongs to the integrity
        pass, where both the row and the store are in hand.
        """
        if self._store is None:
            return {
                "status": MeasurementStatus.NOT_MEASURABLE.value,
                "reason": "no side store was injected; nothing could be made durable",
                "chunk_steps": self._chunk_steps,
                "chunks": [],
                "steps_covered": 0,
            }
        return {
            "status": (
                MeasurementStatus.MEASURED.value
                if not self._failures
                else MeasurementStatus.NOT_MEASURABLE.value
            ),
            "reason": "; ".join(self._failures),
            "chunk_steps": self._chunk_steps,
            "chunks": [dict(chunk) for chunk in self._chunks],
            "steps_covered": self._flushed_through,
            "steps_recorded": int(step_count),
        }

    def _flush(self, series: Any, step_count: int) -> None:
        start, end = self._flushed_through, step_count
        try:
            payload = _slice_payload(
                series,
                start=start,
                end=end,
                candidate_id=self._candidate_id,
                horizon=self._horizon,
                crn_seed=self._crn_seed,
                chunk_index=len(self._chunks),
            )
            ref = self._store.put(payload, schema_id=CHUNK_SCHEMA_ID)
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            # A telemetry failure must not cost a candidate's entire data.
            # It is recorded with its reason and the probe carries on; the
            # seal will report itself unmeasurable, which is the truth.
            self._failures.append(
                f"chunk {len(self._chunks)} ({start}-{end}) could not be "
                f"written: {type(exc).__name__}: {exc}"
            )
            self._flushed_through = end
            return
        entry = {
            "candidate_id": self._candidate_id,
            "horizon": self._horizon,
            "crn_seed": self._crn_seed,
            "chunk_index": len(self._chunks),
            "step_start": start,
            "step_end": end,
            "digest": ref.digest,
        }
        self._chunks.append(entry)
        self._flushed_through = end
        if self._manifest is not None:
            try:
                self._manifest.append(dict(entry))
            except (AttributeError, OSError, TypeError, ValueError) as exc:
                self._failures.append(
                    f"chunk {entry['chunk_index']} reached the store but not "
                    f"the manifest: {type(exc).__name__}: {exc}"
                )


def _slice_payload(
    series: Any,
    *,
    start: int,
    end: int,
    candidate_id: str,
    horizon: int,
    crn_seed: int,
    chunk_index: int,
) -> dict[str, Any]:
    """One chunk, self-describing enough to be read with nothing else."""
    block = series.as_probe_block()
    return {
        "candidate_id": candidate_id,
        "horizon": int(horizon),
        "crn_seed": int(crn_seed),
        "chunk_index": int(chunk_index),
        "step_start": int(start),
        "step_end": int(end),
        "series": {name: list(block[name][start:end]) for name in STEP_ALIGNED_SERIES},
    }


def recover(
    manifest_rows: Sequence[Mapping[str, Any]],
    store: Any,
    *,
    candidate_id: str,
    horizon: int,
) -> dict[str, list[Any]]:
    """Rebuild what a probe measured before it died, from its chunks alone.

    This is the function the whole module exists for. A probe that died at
    step 2900 has no row, so nothing else in the line can see its data; the
    manifest names its chunks and the store holds them, and the two together
    reconstruct every series up to the last flush.

    Chunks out of order or with gaps are refused rather than concatenated: a
    silently gapped series would be step-misaligned, and an offline reader
    joining step 40 of one series to step 39 of another produces features that
    are plausible and wrong.
    """
    mine = sorted(
        (
            row
            for row in manifest_rows
            if str(row.get("candidate_id")) == str(candidate_id)
            and int(row.get("horizon", -1)) == int(horizon)
        ),
        key=lambda row: int(row["chunk_index"]),
    )
    series: dict[str, list[Any]] = {name: [] for name in STEP_ALIGNED_SERIES}
    expected = 0
    for row in mine:
        if int(row["step_start"]) != expected:
            raise ValueError(
                f"chunk {row['chunk_index']} starts at {row['step_start']} but "
                f"{expected} steps have been recovered; a gapped series would "
                "be step-misaligned and nothing downstream could tell"
            )
        payload = store.get({"digest": row["digest"]})
        for name in STEP_ALIGNED_SERIES:
            series[name].extend(payload["series"][name])
        expected = int(row["step_end"])
    return series


def verify_chunk_seal(probe_block: Mapping[str, Any], store: Any) -> tuple[bool, str]:
    """Do the sealed chunks actually concatenate to the series in the row?

    The row contract cannot ask this -- it cannot reach the store -- so it
    checks only that the ranges cover the probe contiguously. This is the
    other half, and it belongs wherever the row and the store are both in
    hand: the integrity pass and the section 12 gate.

    It is the two-path discipline again. The row's series and the chunks were
    written by different code at different moments in the probe, so when they
    disagree one of them is wrong -- and without both, neither is ever
    checked. A seal that says fifty steps are durable while the store holds
    forty-nine is a promise that fails only when someone tries to keep it.
    """
    seal = probe_block.get("chunk_seal")
    if not isinstance(seal, dict) or seal.get("status") != MeasurementStatus.MEASURED.value:
        return True, ""
    rebuilt: dict[str, list[Any]] = {name: [] for name in STEP_ALIGNED_SERIES}
    for chunk in seal.get("chunks", []):
        try:
            payload = store.get({"digest": chunk["digest"]})
        except (KeyError, OSError, TypeError, ValueError) as exc:
            return False, (
                f"chunk {chunk.get('chunk_index')} of the seal cannot be read "
                f"back: {type(exc).__name__}: {exc}"
            )
        for name in STEP_ALIGNED_SERIES:
            rebuilt[name].extend(payload["series"][name])
    for name in STEP_ALIGNED_SERIES:
        recorded = probe_block.get(name)
        if not isinstance(recorded, list):
            return False, f"probe.{name} is missing, so the seal cannot be checked"
        if rebuilt[name] != recorded:
            return False, (
                f"probe.{name} does not match the chunks it was sealed "
                f"against: {len(rebuilt[name])} sealed values against "
                f"{len(recorded)} in the row, differing first at "
                f"{_first_difference(rebuilt[name], recorded)}"
            )
    return True, ""


def _first_difference(left: Sequence[Any], right: Sequence[Any]) -> int:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


__all__ = [
    "ChunkJournal",
    "CHUNK_SCHEMA_ID",
    "recover",
    "verify_chunk_seal",
]
