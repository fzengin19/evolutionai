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
from collections.abc import Iterator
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
    tournament_stage: str = "stage2"
    family: str | None = None
    is_no_op: bool = False
    bucket_losses: dict[str, float] = field(default_factory=dict)
    bucket_gains_vs_no_op: dict[str, float] = field(default_factory=dict)
    mean_gain: float | None = None
    risk_adjusted_gain: float | None = None
    worst_bucket_delta: float | None = None
    train_val_gap: float | None = None
    material_gate_decision: str = "n/a"
    pareto_wins: int = 0
    pareto_bypass_fired: bool = False
    blacklist_hit: bool = False
    cooldown_active: bool = False
    streak_penalty_applied: float = 0.0
    promotion_outcome: str = "n/a"
    commit_id: str | None = None
    rolled_back_at: int | None = None
    mutation_metadata: dict[str, Any] = field(default_factory=dict)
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
        if not d.get("bucket_losses"):
            d["bucket_losses"] = dict(d.get("bucket_val_loss") or {})
        if d.get("mean_gain") is None:
            d["mean_gain"] = d.get("material_mean_gain")
        if d.get("risk_adjusted_gain") is None:
            d["risk_adjusted_gain"] = d.get("material_risk_adjusted_gain")
        if d.get("worst_bucket_delta") is None:
            d["worst_bucket_delta"] = d.get("material_worst_bucket_delta")
        if not d.get("family"):
            try:
                from mind.evolution.action_utils import action_family
                d["family"] = action_family(d.get("action")) or "noop"
            except Exception:
                d["family"] = "noop" if d.get("action") is None else "unknown"
        d["is_no_op"] = bool(d.get("is_no_op") or d.get("action") is None)
        if d.get("material_gate_decision") == "n/a" and d.get("material_gate_reason"):
            d["material_gate_decision"] = (
                "accept" if d.get("material_gate_pass") else str(d["material_gate_reason"])
            )
        if d.get("pareto_wins") == 0 and d.get("pareto_wins_vs_no_op"):
            d["pareto_wins"] = d["pareto_wins_vs_no_op"]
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
        line = (json.dumps(record.to_dict(), ensure_ascii=False) + "\n").encode("utf-8")
        with self.path.open("ab") as f:
            f.write(line)

    def append_many(self, records: list[ArenaRecord]) -> None:
        if not records:
            return
        payload = b"".join(
            (json.dumps(r.to_dict(), ensure_ascii=False) + "\n").encode("utf-8")
            for r in records
        )
        with self.path.open("ab") as f:
            f.write(payload)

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
        if n <= 0 or not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        seen: set[int] = set()
        for raw in self._read_backwards_lines():
            try:
                row = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            tid = int(row.get("tournament_id", -1))
            if len(seen) == n and tid not in seen:
                break
            seen.add(tid)
            rows.append(row)
        rows.reverse()
        return rows

    def __len__(self) -> int:
        if not self.path.exists():
            return 0
        with self.path.open("rb") as f:
            return sum(1 for _ in f)

    def _read_backwards_lines(self, buf_size: int = 8192) -> Iterator[bytes]:
        """Yield non-empty JSONL lines newest-to-oldest with bounded memory."""
        if not self.path.exists():
            return
        with self.path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
            leftover = b""
            while pos > 0:
                read_size = min(buf_size, pos)
                pos -= read_size
                f.seek(pos)
                chunk = f.read(read_size) + leftover
                parts = chunk.split(b"\n")
                leftover = parts[0]
                for line in reversed(parts[1:]):
                    if line:
                        yield line
            if leftover:
                yield leftover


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
    removed = 0
    tmp = p.with_suffix(p.suffix + ".tmp")
    with p.open("rb") as f_in, tmp.open("wb") as f_out:
        for line in f_in:
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                removed += 1
                continue
            if int(row.get("tournament_id", -1)) >= int(next_tournament_id):
                removed += 1
                continue
            f_out.write(raw + b"\n")
        f_out.flush()
        os.fsync(f_out.fileno())
    if removed == 0:
        tmp.unlink(missing_ok=True)
        return 0
    os.replace(tmp, p)
    return removed
