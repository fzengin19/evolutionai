"""Arena log, live tournament, and replay routes."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from mind.config import PATHS, RUNTIME, SELECTION
from mind.evolution.arena_log import ArenaLog
from mind.evolution.replay import replay_arena


router = APIRouter()


def _arena_path() -> Path:
    """Default arena log path under the current run's checkpoint dir."""
    return PATHS.checkpoints / "runs" / RUNTIME.run_name / SELECTION.arena_log_filename


@router.get("/recent")
def get_recent(n: int = 5) -> dict:
    """Return the last `n` tournaments' records (one per candidate).

    Output shape: { "exists": bool, "path": str, "tournaments": [...] }
    Each tournament entry: { "tournament_id": int, "candidates": [record, ...],
                             "winner_action": str | null, "reason": str }
    """
    path = _arena_path()
    log = ArenaLog(path)
    rows = log.last_n_tournaments(max(1, n))
    by_t: dict[int, list[dict]] = {}
    for r in rows:
        by_t.setdefault(r["tournament_id"], []).append(r)

    tournaments: list[dict] = []
    for tid in sorted(by_t.keys()):
        cands = sorted(by_t[tid], key=lambda r: r.get("candidate_idx", 0))
        winner = next((c["action"] for c in cands if c.get("is_winner")), None)
        tournaments.append({
            "tournament_id": tid,
            "winner_action": winner,
            "candidate_count": len(cands),
            "candidates": cands,
        })

    return {
        "exists": path.exists(),
        "path": str(path),
        "total_records": len(rows),
        "tournaments": tournaments,
    }


@router.get("/current")
def get_current() -> dict:
    """In-flight tournament snapshot. `in_flight=False` when nothing's running.

    Populated by `mind/server/tournament_live.py` via the orchestrator's
    progress_cb hook. UI polls this fast (1 s) for the active-branch pulse.
    """
    from mind.server import tournament_live
    return tournament_live.snapshot()


@router.get("/summary")
def get_summary() -> dict:
    """Cheaper endpoint: total record count + last winner only."""
    path = _arena_path()
    log = ArenaLog(path)
    rows = log.read_all()
    last_winner_action: str | None = None
    last_tournament_id: int | None = None
    if rows:
        last_tournament_id = max(r["tournament_id"] for r in rows)
        last_rows = [r for r in rows if r["tournament_id"] == last_tournament_id]
        last_winner_action = next((r["action"] for r in last_rows if r.get("is_winner")), None)
    return {
        "exists": path.exists(),
        "path": str(path),
        "total_records": len(rows),
        "total_tournaments": len({r["tournament_id"] for r in rows}),
        "last_tournament_id": last_tournament_id,
        "last_winner_action": last_winner_action,
    }


@router.get("/raw")
def get_raw() -> StreamingResponse:
    path = _arena_path()

    def _iter():
        if not path.exists():
            return
        with path.open("rb") as f:
            for line in f:
                yield line

    headers = {"X-Arena-Log-Path": str(path)}
    return StreamingResponse(_iter(), media_type="application/jsonl", headers=headers)


@router.get("/replay")
def get_replay(start: int | None = None, end: int | None = None) -> dict:
    path = _arena_path()
    triage_path = path.parent / SELECTION.triage.triage_log_filename
    window = (int(start), int(end)) if start is not None and end is not None else None
    report = replay_arena(
        path,
        triage_log_path=triage_path if triage_path.exists() else None,
        window=window,
    )
    return report.to_dict()


def _family_of(action: str | None) -> str:
    """Top-level mutation family for arena aggregation.

    Mirrors `mind.evolution.sampling._action_family` at the family level
    (without the axis sub-key). Bare actions (no prefix) are atom_swap.
    """
    if action is None:
        return "no_op"
    if ":" in action:
        return action.split(":", 1)[0]
    return "atom_swap"


@router.get("/analysis")
async def get_analysis() -> dict:
    """On-demand aggregates over the whole arena log.

    Cheap enough to recompute per request at typical run sizes (a few
    thousand records). Returns:
      - family_counts: { family: {tries, wins, win_rate} }
      - scatter: [{ppg, loss_mean, action, is_winner}, ...] for plot
      - veto_counts: { reason_or_none: count }
    """
    path = _arena_path()
    log = ArenaLog(path)
    rows = log.read_all()

    family_counts: dict[str, dict[str, int | float]] = {}
    scatter: list[dict] = []
    veto_counts: dict[str, int] = {}

    for r in rows:
        fam = _family_of(r.get("action"))
        bucket = family_counts.setdefault(fam, {"tries": 0, "wins": 0})
        bucket["tries"] = int(bucket["tries"]) + 1
        if r.get("is_winner"):
            bucket["wins"] = int(bucket["wins"]) + 1

        mz = r.get("metric_z_scores") or {}
        ppg = mz.get("ppg")
        loss_mean = mz.get("loss_mean")
        if isinstance(ppg, (int, float)) and isinstance(loss_mean, (int, float)):
            scatter.append({
                "ppg": float(ppg),
                "loss_mean": float(loss_mean),
                "action": r.get("action"),
                "family": fam,
                "is_winner": bool(r.get("is_winner")),
            })

        reason = r.get("veto_reason") or "none"
        veto_counts[reason] = veto_counts.get(reason, 0) + 1

    # Win rate per family for UI readability.
    for fam, b in family_counts.items():
        tries = int(b.get("tries", 0))
        wins = int(b.get("wins", 0))
        b["win_rate"] = round(wins / tries, 4) if tries > 0 else 0.0

    return {
        "exists": path.exists(),
        "path": str(path),
        "total_records": len(rows),
        "total_tournaments": len({r["tournament_id"] for r in rows}),
        "family_counts": family_counts,
        "scatter": scatter,
        "veto_counts": veto_counts,
    }
