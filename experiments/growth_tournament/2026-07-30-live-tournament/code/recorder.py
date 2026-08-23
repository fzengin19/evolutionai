"""Per-event tournament recorder (losers included).

One JSONL file per growth event under ``results/``:

    experiments/growth_tournament/2026-07-30-live-tournament/code/results/
        tournament_event_<N>.jsonl

Every candidate is recorded -- winners AND losers -- so the
downstream lane has the full signal without re-running probes.
Each line is a JSON object with:

    * ``candidate_id`` and the per-candidate ``LegoSpec`` (dumped
      as a plain dict);
    * per-rung ``raw_drop`` values (a list, one per rung reached);
    * the full ``tel`` dict the probe produced (health gate input);
    * the health verdicts: ``hard_broken``, ``quarantined``,
      ``flags``, ``objective_broken_reason``;
    * ``survived`` -- True iff the candidate made it into the
      ranked survivors for the final selection;
    * ``winner`` -- True iff this candidate is the chosen winner;
    * ``degraded`` -- True iff the time budget expired mid-rung
      and the candidate was probed under a partial budget;
    * rung sizes actually run vs planned; wall-clock; peak VRAM.

A ``summary`` record is appended as the LAST line of the file
with the rung-plan, rung-run, fallback flag, wall-clock, peak
VRAM, winner index, and survivor indices. The test reads the
JSONL line-by-line; the runner appends line-by-line.
"""
from __future__ import annotations

import json
import math
import numbers
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _serialise_spec(spec: Any) -> dict:
    """Convert a ``LegoSpec`` into a JSON-safe dict.

    The ``LegoSpec`` is a frozen dataclass; ``asdict`` would work
    directly but the ``extras`` dict may carry non-JSON values
    (none expected, defensive anyway). We coerce keys to ``str``
    and values to ``(int | float | str | bool)``.
    """
    if spec is None:
        return {}
    out: dict = {
        "name": str(getattr(spec, "name", "")),
        "layers": _json_safe([dict(layer) for layer in getattr(spec, "layers", ())]),
        "hyper_ports": _json_safe(list(getattr(spec, "hyper_ports", ()))),
        "gate_type": str(getattr(spec, "gate_type", "plastic")),
        "exit_gate": bool(getattr(spec, "exit_gate", False)),
        "exit_gate_max_iters": int(getattr(spec, "exit_gate_max_iters", 2)),
    }
    extras = getattr(spec, "extras", None)
    if isinstance(extras, dict):
        out["extras"] = _json_safe({str(k): v for k, v in extras.items()})
    return out


def _serialise_tel(tel: dict | None) -> dict:
    """JSON-safe copy of a probe ``tel`` dict (drops non-finite float sentinels)."""
    if not tel:
        return {}
    return _json_safe({str(k): v for k, v in tel.items()})


def _safe_float(v: Any) -> Any:
    """Pass-through for JSON-safe scalars; float -> finite-or-None; str/int/bool kept."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, numbers.Integral):
        return int(v)
    if isinstance(v, numbers.Real):
        value = float(v)
        return value if math.isfinite(value) else None
    return v


def _json_safe(value: Any) -> Any:
    """Recursively convert values accepted by the JSONL contract."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return _safe_float(value)


@dataclass
class TournamentRecorder:
    """One-file-per-event JSONL recorder.

    The recorder writes each line as soon as ``record_candidate``
    is called so a partial run still leaves a usable file
    (losers included). ``finalize`` appends the summary line and
    flushes.
    """

    out_dir: Path
    event_index: int
    wall_clock_start: float = field(default_factory=time.perf_counter)
    peak_vram_bytes: int = 0
    _path: Path | None = field(default=None, init=False)
    _handle: Any = field(default=None, init=False)
    _n_rows: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._path = self.out_dir / f"tournament_event_{int(self.event_index):04d}.jsonl"
        # Open in append mode; truncate-any-previous so re-runs
        # produce a clean record for the same event_index.
        # `[2026-08-23 diagnostics]` EVOLUTIONAI_KEEP_TOURNAMENT_ROWS=1
        # switches to APPEND + per-row attempt stamps so repeated
        # in-place retries of the same event_index cannot erase each
        # other's evidence (a retry loop was exactly where the v9
        # campaign's per-candidate death reasons vanished). Default
        # behaviour stays byte-identical.
        import os as _os

        self._keep_rows = _os.environ.get(
            "EVOLUTIONAI_KEEP_TOURNAMENT_ROWS", ""
        ) == "1"
        self._handle = self._path.open(
            "a" if self._keep_rows else "w", encoding="utf-8"
        )

    @property
    def path(self) -> Path:
        assert self._path is not None
        return self._path

    def record_candidate(
        self,
        *,
        candidate_idx: int = -1,
        candidate_id: str,
        spec: Any,
        raw_drops_per_rung: list[float | None],
        tel: dict | None,
        tel_per_rung: list[dict] | None = None,
        health_verdicts: list[dict] | None = None,
        health_flags: dict | None,
        hard_broken: bool,
        quarantined: bool,
        objective_broken_reason: str | None,
        survived: bool,
        winner: bool,
        degraded: bool,
    ) -> None:
        row = {
            "row_kind": "candidate",
            "candidate_idx": int(candidate_idx),
            "candidate_id": str(candidate_id),
            **(
                {"attempt_started": float(self.wall_clock_start)}
                if self._keep_rows
                else {}
            ),
            "spec": _serialise_spec(spec),
            "raw_drops_per_rung": _json_safe(raw_drops_per_rung),
            "loss_drop_vs_base_last_window": _safe_float(
                next(
                    (value for value in reversed(raw_drops_per_rung) if value is not None),
                    None,
                )
            ),
            "tel": _serialise_tel(tel),
            "tel_per_rung": _json_safe(tel_per_rung or []),
            "health_verdicts": _json_safe(health_verdicts or []),
            "health_flags": _json_safe(health_flags or {}),
            "hard_broken": bool(hard_broken),
            "quarantined": bool(quarantined),
            "objective_broken_reason": objective_broken_reason,
            "survived": bool(survived),
            "winner": bool(winner),
            "degraded": bool(degraded),
        }
        self._write_row(row)

    def record_full_features(
        self,
        *,
        candidate_idx: int,
        features: dict[str, Any],
    ) -> None:
        """Write a SECOND row shape (``row_kind: full_features``) to the SAME
        ``tournament_event_NNNN.jsonl`` file as ``record_candidate``. The
        row carries EVERY field of ``features`` (the 136-field row built
        by ``full_feature_row.build_full_feature_row``), JSON-safe coerced
        via ``_json_safe``.

        Additive only: ``record_candidate`` rows (the existing verified
        shape, used by ``next_event`` health/ranking) are untouched; this
        is a SECOND row per candidate, NOT a replacement. Existing
        callers that never call this method are byte-identical.

        The discriminator is ``row_kind`` (the recorder's existing field
        -- ``candidate`` is the existing value; ``full_features`` is the
        new one). Existing parsers that ignore unknown row_kinds stay
        unchanged.
        """
        # The ``features`` dict carries its own ``row_kind`` / ``builder_id``
        # / ``selection_null_reason`` (stamped by build_full_feature_row);
        # we surface them at the TOP level of the row so a downstream
        # consumer can route on the same key regardless of which row shape
        # it is looking at.
        row = _json_safe(dict(features))
        # The recorder's discriminator -- the contract is the ``row_kind``
        # the builder stamped on the features dict, but we ALSO surface it
        # here so a row that arrived without the builder's stamp is still
        # routable (defensive: never trust an upstream-only stamp).
        row.setdefault("row_kind", "full_features")
        row["candidate_idx"] = int(candidate_idx)
        self._write_row(row)

    def finalize(
        self,
        *,
        rungs_planned: list[int],
        rungs_actually_run: list[int],
        candidates_probed: int,
        survivor_indices: list[int],
        winner_index: int | None,
        winner_spec: Any = None,
        fallback: str | None,
        budget_seconds: float,
        degraded: bool,
        budget_expired: bool | None = None,
        candidate_shortfall: int = 0,
    ) -> None:
        wall_clock = float(time.perf_counter() - self.wall_clock_start)
        summary = {
            "row_kind": "summary",
            "rungs_planned": [int(x) for x in rungs_planned],
            "rungs_actually_run": [int(x) for x in rungs_actually_run],
            "candidates_probed": int(candidates_probed),
            "survivor_indices": [int(i) for i in survivor_indices],
            "winner_index": (int(winner_index) if winner_index is not None else None),
            "winner_spec": _serialise_spec(winner_spec),
            "fallback": (str(fallback) if fallback is not None else None),
            # JSON has no Infinity literal; an unbounded budget is
            # recorded as null while finite budgets retain seconds.
            "budget_seconds": _safe_float(float(budget_seconds)),
            "wall_clock_seconds": float(wall_clock),
            "peak_vram_bytes": int(self.peak_vram_bytes),
            "degraded": bool(degraded),
            # This is the exact deadline check result from the recipe;
            # it must not be reconstructed from ``degraded`` or elapsed
            # time after finalisation.
            "budget_expired": (
                bool(budget_expired)
                if isinstance(budget_expired, bool)
                else None
            ),
            "candidate_shortfall": int(candidate_shortfall),
        }
        self._write_row(summary)
        self._handle.close()
        self._handle = None

    def _write_row(self, row: dict) -> None:
        if self._handle is None:
            raise RuntimeError("TournamentRecorder already finalised")
        # ``allow_nan=False`` keeps a single non-finite from silently
        # corrupting the JSONL (downstream parsers must FAIL LOUDLY).
        self._handle.write(json.dumps(row, allow_nan=False))
        self._handle.write("\n")
        self._handle.flush()
        self._n_rows += 1

    @property
    def n_rows(self) -> int:
        return int(self._n_rows)


__all__ = ["TournamentRecorder"]
