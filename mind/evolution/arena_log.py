"""JSONL arena log writer + reader.

Each tournament emits one record per candidate. The log is append-only during
normal training. On checkpoint resume, abandoned future-branch rows may be
trimmed so sampler history matches the checkpoint state.

Record schema lives in `docs/specs/SELECTION_ENGINE_SPEC.md §8`. This module
deliberately doesn't enforce that schema beyond "must be JSON-serializable" —
record fields evolve and old logs should still parse with future readers.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ArenaRecord:
    """A single candidate's outcome inside one tournament."""
    tournament_id: int
    candidate_idx: int
    action: str | None
    slot_role: str
    veto_reason: str | None
    post_probe_veto_reason: str | None = None
    bucket_val_loss: dict[str, float] = field(default_factory=dict)
    loss_eval_pts: list[float] = field(default_factory=list)
    grad_norm_history: list[float] = field(default_factory=list)
    param_delta_M: float = 0.0
    probe_param_delta_M: float = 0.0
    net_param_delta_M: float = 0.0
    probe_wall_clock_sec: float = 0.0
    composite_score: float | None = None
    metric_z_scores: dict[str, float] = field(default_factory=dict)
    material_mean_gain: float | None = None
    material_risk_adjusted_gain: float | None = None
    material_worst_bucket_delta: float | None = None
    material_gate_pass: bool = False
    material_gate_reason: str | None = None
    promotion_eligible: bool = False
    promotion_attempted: bool = False
    promotion_passed: bool = False
    promotion_bucket_val_loss: dict[str, float] = field(default_factory=dict)
    promotion_no_op_bucket_val_loss: dict[str, float] = field(default_factory=dict)
    promotion_mean_gain: float | None = None
    promotion_risk_adjusted_gain: float | None = None
    promotion_worst_bucket_delta: float | None = None
    pareto_wins_vs_no_op: int = 0
    diversity_penalty: float = 0.0
    diversity_bonus: float = 0.0
    bootstrap_ci: tuple[float, float] | None = None
    ci_overlaps_no_op: bool = False
    is_winner: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # JSON has no tuples — convert to a 2-list.
        if d.get("bootstrap_ci") is not None:
            d["bootstrap_ci"] = list(d["bootstrap_ci"])
        return d


class ArenaLog:
    """Append-only JSONL writer at a fixed path. Safe to re-open mid-run."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: ArenaRecord) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def append_many(self, records: list[ArenaRecord]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                out.append(json.loads(line))
        return out

    def last_n_tournaments(self, n: int) -> list[dict[str, Any]]:
        """All records from the most recent `n` distinct tournament_ids."""
        rows = self.read_all()
        if not rows:
            return []
        ids = sorted({r["tournament_id"] for r in rows})[-n:]
        idset = set(ids)
        return [r for r in rows if r["tournament_id"] in idset]

    def __len__(self) -> int:
        return len(self.read_all())


def truncate_jsonl_to_tournament_index(path: Path | str, next_tournament_id: int) -> int:
    """Drop records at or beyond the checkpoint's next tournament id.

    Arena and triage logs are append-only during normal training. On checkpoint
    resume, however, the checkpoint's SM state may point to an earlier
    tournament than the tail of the existing log. Keeping those abandoned
    future-branch rows pollutes sampler history and can duplicate tournament
    ids. This helper trims only the rows the resumed run has not reached yet.

    Returns the number of removed rows.
    """
    p = Path(path)
    if not p.exists():
        return 0
    rows: list[dict[str, Any]] = []
    removed = 0
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if int(row.get("tournament_id", -1)) >= int(next_tournament_id):
                removed += 1
                continue
            rows.append(row)
    if removed == 0:
        return 0
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return removed
