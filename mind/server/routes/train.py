"""Faz 3 — training routes (long-running background tasks).

The UI is button-only — clients POST `{"preset": "smoke"|"full"}` and the
server loads the matching `TrainPreset` from `mind.config`. No raw
hyperparameters cross the network boundary (see `feedback_no_ui_knobs.md`).
"""
from __future__ import annotations

import sys
import threading
import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import torch
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS_DIR = _PROJECT_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


router = APIRouter()


_LOCK = threading.Lock()
_TASKS: dict[str, dict[str, Any]] = {}
_STOP_FLAGS: dict[str, threading.Event] = {}
_ACTIVE_TASK_ID: str | None = None


class TrainStartRequest(BaseModel):
    preset: Literal["smoke", "full"] = Field(default="smoke")


def _build_model_for_train() -> torch.nn.Module:
    from mind.config import MODEL
    from mind.model.mind_model import MindModel
    return MindModel(
        vocab_size=MODEL.vocab_size,
        dim=MODEL.dim,
        n_layers=MODEL.n_layers,
        n_heads=MODEL.n_heads,
        head_dim=MODEL.head_dim,
        ffn_mult=MODEL.ffn_mult,
        max_seq_len=MODEL.max_seq_len,
        tied_embeddings=MODEL.tied_embeddings,
        position_kind=MODEL.position_kind,
        attention_kind=MODEL.attention_kind,
        ffn_kind=MODEL.ffn_kind,
        norm_kind=MODEL.norm_kind,
        cross_layer_kind=MODEL.cross_layer_kind,
    ).cuda()


def _runner(task_id: str, preset_name: str) -> None:
    global _ACTIVE_TASK_ID
    from mind.config import PATHS, SELECTION, TRAIN_PRESETS
    from mind.data.corpus import MemmapCorpus
    from mind.server import tournament_live
    from mind.training.engine import EngineConfig, train
    from mind.training.state_machine import EngineSMState

    stop_flag = _STOP_FLAGS[task_id]
    preset = TRAIN_PRESETS[preset_name]
    enable_evolution = (preset_name == "full")

    try:
        train_corpus = MemmapCorpus(_PROJECT_ROOT / preset.train_bin, seq_len=preset.seq_len)
        val_corpus = MemmapCorpus(_PROJECT_ROOT / preset.val_bin, seq_len=preset.seq_len)
        # Evolution mode wants per-bucket eval. Smoke runs vanilla and never
        # plates (100 steps < plato_min_steps_before_fire), so leave it out.
        bucket_corpora: dict[str, Any] | None = None
        train_bucket_corpora: dict[str, Any] | None = None
        sm_state: EngineSMState | None = None
        arena_log_path: Path | None = None
        evolution_cb = None
        if enable_evolution:
            # Faz 11: discover_available_buckets(include_v1=True) picks up V0
            # plus any V1 buckets whose tokenized .bin exists on disk. Missing
            # V1 files are silently skipped so V0-only runs still work.
            from mind.data.buckets import load_bucket_corpora, load_train_corpora
            tokenized_dir = _PROJECT_ROOT / "data/tokenized"
            bucket_corpora = load_bucket_corpora(
                tokenized_dir, seq_len=preset.seq_len, include_v1=True,
            )
            if not bucket_corpora:
                raise RuntimeError(f"no tokenized bucket .bin files found in {tokenized_dir}")
            # Training draws from the LARGE per-bucket *_train.bin files (held-out
            # eval = bucket_corpora's *_dev.bin stays disjoint). Falls back to the
            # eval bins if no separate _train.bin exists (legacy single-file setup).
            train_bucket_corpora = load_train_corpora(
                tokenized_dir, seq_len=preset.seq_len, include_v1=True,
            )
            if not train_bucket_corpora:
                # Legacy / no-split fallback: reuse eval files for training (data leak).
                train_bucket_corpora = dict(bucket_corpora)
            sm_state = EngineSMState()
            arena_log_path = PATHS.checkpoints / "runs" / preset.run_name / SELECTION.arena_log_filename
            evolution_cb = tournament_live.progress_cb_factory()

        model = _build_model_for_train()

        cfg = EngineConfig(
            total_steps=preset.total_steps,
            batch_size=preset.batch_size,
            seq_len=preset.seq_len,
            peak_lr=preset.peak_lr,
            warmup_steps=min(preset.warmup_steps, max(1, preset.total_steps // 2)),
            min_lr=preset.min_lr,
            post_commit_damp_window=preset.post_commit_damp_window,
            post_commit_damp_factor=preset.post_commit_damp_factor,
            val_every=preset.val_every,
            val_batches=preset.val_batches,
            ckpt_every=preset.ckpt_every,
            log_every=preset.log_every,
            weight_decay=preset.weight_decay,
            grad_clip=preset.grad_clip,
            seed=preset.seed,
            run_name=preset.run_name,
        )
        ckpt_dir = PATHS.checkpoints / "runs" / preset.run_name
        
        resume_ckpt_path = None
        if ckpt_dir.exists():
            ckpts = list(ckpt_dir.glob("ckpt_step_*.pt"))
            if ckpts:
                # Use standard sorting by step number
                resume_ckpt_path = max(ckpts, key=lambda p: int(p.stem.split("_")[-1]))

        def on_progress(p) -> None:
            with _LOCK:
                _TASKS[task_id] = p.as_dict(cfg.total_steps) | {
                    "task_id": task_id,
                    "preset": preset_name,
                    "evolution_enabled": enable_evolution,
                }

        train(
            model, train_corpus, val_corpus, cfg, ckpt_dir,
            cb=on_progress, stop_flag=stop_flag,
            bucket_corpora=bucket_corpora,
            train_bucket_corpora=train_bucket_corpora,
            sm_state=sm_state,
            arena_log_path=arena_log_path,
            enable_evolution=enable_evolution,
            evolution_progress_cb=evolution_cb,
            resume_ckpt_path=resume_ckpt_path,
        )
    except Exception as exc:  # noqa: BLE001
        with _LOCK:
            existing = _TASKS.get(task_id, {})
            existing.update({
                "phase": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "task_id": task_id,
                "preset": preset_name,
            })
            _TASKS[task_id] = existing
    finally:
        try:
            del model  # noqa: F821
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        with _LOCK:
            if _ACTIVE_TASK_ID == task_id:
                _ACTIVE_TASK_ID = None


@router.post("/start")
def start(req: TrainStartRequest) -> dict[str, Any]:
    global _ACTIVE_TASK_ID
    from mind.config import TRAIN_PRESETS

    if not torch.cuda.is_available():
        raise HTTPException(status_code=500, detail="CUDA not available")

    with _LOCK:
        if _ACTIVE_TASK_ID is not None and _TASKS.get(_ACTIVE_TASK_ID, {}).get("phase") not in (
            "done", "error", "stopped"
        ):
            return {"task_id": _ACTIVE_TASK_ID, "reused": True, "state": _TASKS[_ACTIVE_TASK_ID]}

        preset = TRAIN_PRESETS[req.preset]
        task_id = uuid.uuid4().hex[:12]
        _STOP_FLAGS[task_id] = threading.Event()
        _TASKS[task_id] = {
            "task_id": task_id,
            "preset": req.preset,
            "phase": "starting",
            "step": 0,
            "total_steps": preset.total_steps,
            "pct": 0.0,
            "error": "",
            "started_at": time.time(),
            "elapsed_s": 0.0,
            "eta_s": 0.0,
            "train_loss": float("nan"),
            "val_loss": float("nan"),
            "lr": 0.0,
            "grad_norm": 0.0,
            "grad_scale": 0.0,
            "underflow_skipped": 0,
            "tokens_per_sec": 0.0,
            "history": [],
            "cfg": {
                "run_name": preset.run_name,
                "total_steps": preset.total_steps,
                "batch_size": preset.batch_size,
                "seq_len": preset.seq_len,
                "peak_lr": preset.peak_lr,
                "warmup_steps": preset.warmup_steps,
                "val_every": preset.val_every,
                "ckpt_every": preset.ckpt_every,
            },
        }
        _ACTIVE_TASK_ID = task_id

    threading.Thread(target=_runner, args=(task_id, req.preset), daemon=True,
                     name=f"train-{task_id}").start()
    with _LOCK:
        return {"task_id": task_id, "reused": False, "state": deepcopy(_TASKS[task_id])}


@router.get("/status")
def status(task_id: str = Query(...)) -> dict[str, Any]:
    with _LOCK:
        snap = _TASKS.get(task_id)
        if snap is None:
            raise HTTPException(status_code=404, detail=f"task_id={task_id} not found")
        snap = deepcopy(snap)
    if snap["phase"] not in ("done", "error", "stopped"):
        snap["elapsed_s"] = round(time.time() - snap["started_at"], 1)
    return snap


@router.post("/stop")
def stop(task_id: str = Query(...)) -> dict[str, Any]:
    with _LOCK:
        if task_id not in _TASKS:
            raise HTTPException(status_code=404, detail=f"task_id={task_id} not found")
        flag = _STOP_FLAGS.get(task_id)
    if flag is not None:
        flag.set()
    return {"task_id": task_id, "stop_requested": True}


@router.get("/active")
def active() -> dict[str, Any]:
    with _LOCK:
        return {"active_task_id": _ACTIVE_TASK_ID}


@router.get("/presets")
def presets() -> dict[str, Any]:
    """Expose available presets so the UI can label its buttons consistently."""
    from mind.config import TRAIN_PRESETS
    return {
        name: {
            "run_name": p.run_name,
            "total_steps": p.total_steps,
            "batch_size": p.batch_size,
            "seq_len": p.seq_len,
            "peak_lr": p.peak_lr,
        }
        for name, p in TRAIN_PRESETS.items()
    }


@router.get("/skyladder")
async def get_skyladder() -> dict[str, Any]:
    """Faz 13.B — current SkyLadder curriculum status for the UI status box.

    Returns the singleton populated by the engine (level index, current
    max_seq_len, commits accumulated at this level, last ramp event).
    `active=False` when no evolution run is in flight.
    """
    from mind.server import skyladder_live
    return skyladder_live.snapshot()


class ManageCheckpointsRequest(BaseModel):
    run_name: str
    action: Literal["clean", "reset"]

@router.post("/checkpoints/manage")
def manage_checkpoints(req: ManageCheckpointsRequest) -> dict[str, Any]:
    global _ACTIVE_TASK_ID
    from mind.config import PATHS
    import shutil

    with _LOCK:
        if _ACTIVE_TASK_ID is not None:
            active_phase = _TASKS.get(_ACTIVE_TASK_ID, {}).get("phase")
            if active_phase not in ("done", "error", "stopped"):
                raise HTTPException(status_code=400, detail="Cannot manage checkpoints while training is active.")
                
    run_dir = PATHS.checkpoints / "runs" / req.run_name
    if not run_dir.exists():
        return {"run_name": req.run_name, "action": req.action, "deleted": 0, "freed_mb": 0.0}

    deleted_count = 0
    freed_bytes = 0

    if req.action == "reset":
        for p in run_dir.rglob("*"):
            if p.is_file():
                freed_bytes += p.stat().st_size
        shutil.rmtree(run_dir, ignore_errors=True)
        return {"run_name": req.run_name, "action": "reset", "freed_mb": round(freed_bytes / (1024 * 1024), 2)}

    elif req.action == "clean":
        ckpts = list(run_dir.glob("ckpt_step_*.pt"))
        if not ckpts:
            return {"run_name": req.run_name, "action": "clean", "deleted": 0, "freed_mb": 0.0}
            
        latest_ckpt = max(ckpts, key=lambda p: int(p.stem.split("_")[-1]))
        
        for p in ckpts:
            if p != latest_ckpt:
                freed_bytes += p.stat().st_size
                p.unlink()
                sidecar = p.with_suffix(".json")
                if sidecar.exists():
                    freed_bytes += sidecar.stat().st_size
                    sidecar.unlink()
                deleted_count += 1
                
        return {
            "run_name": req.run_name, 
            "action": "clean", 
            "deleted": deleted_count, 
            "freed_mb": round(freed_bytes / (1024 * 1024), 2)
        }


@router.get("/checkpoints")
def list_checkpoints(run_name: str = Query("v0_genesis")) -> dict[str, Any]:
    from mind.config import PATHS
    run_dir = PATHS.checkpoints / "runs" / run_name
    items = []
    if run_dir.exists():
        for p in sorted(run_dir.glob("ckpt_step_*.pt")):
            items.append({
                "path": str(p),
                "step": int(p.stem.split("_")[-1]),
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "mtime": p.stat().st_mtime,
            })
    return {"run_name": run_name, "checkpoints": items}
