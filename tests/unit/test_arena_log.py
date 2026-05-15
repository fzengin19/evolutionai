"""Arena log JSONL round-trip tests (Faz 5)."""
from __future__ import annotations

from pathlib import Path

from mind.evolution.arena_log import ArenaLog, ArenaRecord, truncate_jsonl_to_tournament_index


def _rec(t_id: int, cand_idx: int, action: str | None = None) -> ArenaRecord:
    return ArenaRecord(
        tournament_id=t_id,
        candidate_idx=cand_idx,
        action=action,
        slot_role="no_op" if action is None else "uniform",
        veto_reason=None,
        bucket_val_loss={"tr_dev": 5.0, "en_dev": 5.2},
        loss_eval_pts=[9.0, 8.0, 7.0, 6.5, 6.0],
        grad_norm_history=[1.0, 1.0],
        param_delta_M=0.0,
        probe_wall_clock_sec=30.0,
        composite_score=0.1,
        metric_z_scores={"loss_mean": 0.5, "loss_worst": 0.5,
                         "loss_var": 0.0, "grad_stable": 0.0,
                         "ppg": 0.0, "ppt": 0.0},
        pareto_wins_vs_no_op=3,
        bootstrap_ci=(4.9, 5.3),
        ci_overlaps_no_op=True,
        is_winner=False,
    )


def test_append_and_read_round_trip(tmp_path: Path):
    log = ArenaLog(tmp_path / "arena.jsonl")
    log.append(_rec(0, 0))
    log.append(_rec(0, 1, action="0.attention.softmax_to_relu2"))

    rows = log.read_all()
    assert len(rows) == 2
    assert rows[0]["tournament_id"] == 0
    assert rows[1]["action"] == "0.attention.softmax_to_relu2"
    assert rows[1]["bootstrap_ci"] == [4.9, 5.3]   # tuple → list


def test_empty_path_returns_empty_list(tmp_path: Path):
    log = ArenaLog(tmp_path / "missing.jsonl")
    assert log.read_all() == []
    assert len(log) == 0


def test_append_creates_parent_dirs(tmp_path: Path):
    nested = tmp_path / "runs" / "v0_genesis" / "arena.jsonl"
    log = ArenaLog(nested)
    log.append(_rec(0, 0))
    assert nested.exists()


def test_append_many_writes_each_on_its_own_line(tmp_path: Path):
    log = ArenaLog(tmp_path / "arena.jsonl")
    log.append_many([_rec(0, i) for i in range(5)])
    raw_lines = (tmp_path / "arena.jsonl").read_text().strip().split("\n")
    assert len(raw_lines) == 5


def test_last_n_tournaments(tmp_path: Path):
    log = ArenaLog(tmp_path / "arena.jsonl")
    for tid in range(10):
        log.append(_rec(tid, 0))
        log.append(_rec(tid, 1, action=f"0.attention.softmax_to_relu2"))
    last_3 = log.last_n_tournaments(3)
    assert {r["tournament_id"] for r in last_3} == {7, 8, 9}
    assert len(last_3) == 6   # 2 records × 3 tournaments


def test_record_to_dict_handles_none_bootstrap_ci():
    r = _rec(0, 0)
    r.bootstrap_ci = None
    d = r.to_dict()
    assert d["bootstrap_ci"] is None


def test_round_trip_preserves_turkish_text(tmp_path: Path):
    """ensure_ascii=False keeps Turkish characters readable."""
    log = ArenaLog(tmp_path / "arena.jsonl")
    r = _rec(0, 0)
    r.bucket_val_loss = {"türkçe_dev": 5.0, "en_dev": 5.2}
    log.append(r)
    raw = (tmp_path / "arena.jsonl").read_text(encoding="utf-8")
    assert "türkçe_dev" in raw


def test_truncate_jsonl_to_tournament_index_removes_future_branch(tmp_path: Path):
    log = ArenaLog(tmp_path / "arena.jsonl")
    for tid in [0, 1, 2, 3]:
        log.append(_rec(tid, 0, action=f"micro:{tid}.kerple_log_p_init.to_-1"))

    removed = truncate_jsonl_to_tournament_index(log.path, next_tournament_id=2)

    rows = log.read_all()
    assert removed == 2
    assert [r["tournament_id"] for r in rows] == [0, 1]


def test_truncate_jsonl_to_tournament_index_missing_file_is_noop(tmp_path: Path):
    removed = truncate_jsonl_to_tournament_index(tmp_path / "missing.jsonl", next_tournament_id=2)
    assert removed == 0
