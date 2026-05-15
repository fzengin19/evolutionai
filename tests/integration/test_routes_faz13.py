"""Faz 13.B — REST endpoints (signals, skyladder, V1 prep, arena analysis)."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from mind.evolution.arena_log import ArenaLog, ArenaRecord
from mind.server import signals_live, skyladder_live
from mind.server.app import create_app
from mind.signals.collector import LayerSignals, SignalSnapshot
from mind.training.skyladder import SkyLadderState


pytestmark = pytest.mark.asyncio


def _client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=create_app())
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


async def test_signals_latest_idle_when_no_training():
    signals_live.clear()
    async with _client() as client:
        r = await client.get("/api/signals/latest")
    assert r.status_code == 200
    body = r.json()
    assert body["step"] is None
    assert body["layers"] == []


async def test_signals_latest_returns_populated_snapshot():
    signals_live.clear()
    snap = SignalSnapshot(step=42, layers=[
        LayerSignals(layer_idx=0, attn_entropy=0.3, grad_norm=1.1, saturation=0.05),
        LayerSignals(layer_idx=1, attn_entropy=0.5, grad_norm=0.9, saturation=0.02),
    ])
    signals_live.update(snap)
    async with _client() as client:
        r = await client.get("/api/signals/latest")
    body = r.json()
    assert body["step"] == 42
    assert len(body["layers"]) == 2
    assert body["layers"][0]["layer_idx"] == 0
    assert body["layers"][0]["grad_norm"] == pytest.approx(1.1)


async def test_skyladder_idle_when_no_training():
    skyladder_live.clear()
    async with _client() as client:
        r = await client.get("/api/train/skyladder")
    assert r.status_code == 200
    body = r.json()
    assert body["active"] is False
    assert body["current_level"] is None


async def test_skyladder_reflects_engine_updates():
    skyladder_live.clear()
    state = SkyLadderState(current_level=1, commits_at_level=2, last_ramp_step=420)
    skyladder_live.update_state(state)
    skyladder_live.record_ramp({
        "step": 420, "to_level": 1, "to_max_seq_len": 512,
        "reason": "L0→L1 (seq 256 → 512)",
    })
    async with _client() as client:
        body = (await client.get("/api/train/skyladder")).json()
    assert body["active"] is True
    assert body["current_level"] == 1
    assert body["max_seq_len"] == 512
    assert body["commits_at_level"] == 2
    assert body["last_ramp_event"]["to_max_seq_len"] == 512


async def test_prepare_v1_returns_501_when_unconfigured():
    """V1_DATA_PREP defaults both repos to None — endpoint should refuse."""
    async with _client() as client:
        r = await client.post("/api/data/prepare_v1/start")
    assert r.status_code == 501
    assert "not configured" in r.json()["detail"]


async def test_prepare_v1_config_reports_unconfigured():
    async with _client() as client:
        body = (await client.get("/api/data/prepare_v1/config")).json()
    assert body["tr_long"]["configured"] is False
    assert body["code"]["configured"] is False
    assert body["recall"]["configured"] is False


async def test_arena_analysis_empty_log(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "mind.server.routes.arena._arena_path",
        lambda: tmp_path / "arena.jsonl",
    )
    async with _client() as client:
        body = (await client.get("/api/arena/analysis")).json()
    assert body["total_records"] == 0
    assert body["family_counts"] == {}
    assert body["scatter"] == []
    assert body["veto_counts"] == {}


async def test_arena_analysis_aggregates_families_and_vetoes(tmp_path: Path, monkeypatch):
    log_path = tmp_path / "arena.jsonl"
    monkeypatch.setattr(
        "mind.server.routes.arena._arena_path",
        lambda: log_path,
    )
    log = ArenaLog(log_path)
    # Three tournaments, a mix of families and veto reasons.
    log.append(ArenaRecord(
        tournament_id=0, candidate_idx=0, action=None, slot_role="no_op",
        veto_reason=None, bucket_val_loss={"a": 1.0},
        loss_eval_pts=[1.0], metric_z_scores={"ppg": 0.0, "loss_mean": 0.0},
        is_winner=False,
    ))
    log.append(ArenaRecord(
        tournament_id=0, candidate_idx=1, action="atom:0.ffn=swiglu",
        slot_role="explore", veto_reason=None, bucket_val_loss={"a": 0.95},
        loss_eval_pts=[0.95], metric_z_scores={"ppg": 0.4, "loss_mean": 0.5},
        is_winner=True,
    ))
    log.append(ArenaRecord(
        tournament_id=1, candidate_idx=0, action="width:0.ffn.h128_to_h256",
        slot_role="explore", veto_reason="regression",
        bucket_val_loss={"a": 1.2}, loss_eval_pts=[1.2],
        metric_z_scores={"ppg": -0.6, "loss_mean": -0.7},
        is_winner=False,
    ))
    log.append(ArenaRecord(
        tournament_id=1, candidate_idx=1, action="topology:0.none_to_single_skip",
        slot_role="uniform", veto_reason=None, bucket_val_loss={"a": 0.92},
        loss_eval_pts=[0.92], metric_z_scores={"ppg": 0.3, "loss_mean": 0.3},
        is_winner=True,
    ))

    async with _client() as client:
        body = (await client.get("/api/arena/analysis")).json()
    assert body["total_records"] == 4
    assert body["total_tournaments"] == 2
    families = body["family_counts"]
    assert families["no_op"]["tries"] == 1
    assert families["atom"]["wins"] == 1
    assert families["atom"]["win_rate"] == 1.0
    assert families["width"]["wins"] == 0
    assert families["topology"]["wins"] == 1
    # Scatter has all 4 records (each had ppg + loss_mean numerically).
    assert len(body["scatter"]) == 4
    # Veto counts: 3 "none" + 1 "regression".
    assert body["veto_counts"]["none"] == 3
    assert body["veto_counts"]["regression"] == 1
