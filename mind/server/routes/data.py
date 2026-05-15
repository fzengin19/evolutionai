"""Faz 2b — corpus preparation routes (long-running background tasks).

Pattern: client POSTs `/prepare/start` → server spawns a daemon thread that
runs the streaming/tokenizing pipeline, writes progress to a shared dict.
Client polls `/prepare/status?task_id=X` every ~1s and renders.

Only one prepare task may run at a time (simpler, no concurrency benefit on
single GPU/CPU). Re-POSTing `/start` while a task is running returns the
existing task_id instead of spawning a duplicate.
"""
from __future__ import annotations

import sys
import threading
import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS_DIR = _PROJECT_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


router = APIRouter()


# ---------- in-memory task registry ----------

_TASK_LOCK = threading.Lock()
_TASKS: dict[str, dict[str, Any]] = {}
_ACTIVE_TASK_ID: str | None = None


def _new_task_state(
    task_id: str, spec: list[dict[str, Any]], kind: str = "v0",
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "kind": kind,
        "spec": spec,
        "phase": "queued",
        "error": "",
        "started_at": time.time(),
        "elapsed_s": 0.0,
        "buckets": [],
    }


def _set_state(task_id: str, snapshot: dict[str, Any]) -> None:
    with _TASK_LOCK:
        _TASKS[task_id]["phase"] = snapshot.get("phase", _TASKS[task_id]["phase"])
        _TASKS[task_id]["error"] = snapshot.get("error", _TASKS[task_id]["error"])
        _TASKS[task_id]["elapsed_s"] = snapshot.get("elapsed_s", 0.0)
        _TASKS[task_id]["buckets"] = snapshot.get("buckets", [])


# ---------- API ----------

@router.post("/prepare/start")
def prepare_start() -> dict[str, Any]:
    """Spawn the dev corpus prep using the `DATA_PREP` preset from mind.config.

    The UI has no knobs (see `feedback_no_ui_knobs.md`); if the target sizes
    or sources need to change, edit `DATA_PREP` in `mind/config.py`.
    """
    global _ACTIVE_TASK_ID
    from mind.config import DATA_PREP

    with _TASK_LOCK:
        if _ACTIVE_TASK_ID is not None:
            existing = _TASKS.get(_ACTIVE_TASK_ID, {})
            if existing.get("phase") in ("queued", "streaming"):
                if existing.get("kind", "v0") == "v0":
                    return {"task_id": _ACTIVE_TASK_ID, "reused": True, "state": existing}
                raise HTTPException(
                    status_code=409,
                    detail=f"another prep task is running (kind={existing.get('kind')})",
                )

    spec = [
        {
            "bucket": "tr_dev",
            "repo": DATA_PREP.tr_repo,
            "config": DATA_PREP.tr_config,
            "tokens": DATA_PREP.tr_tokens,
            "filename": "tr_train.bin",
            "dev_filename": "tr_dev.bin",
            "dev_tokens": DATA_PREP.dev_tokens_per_lang,
            "language": "tr",
        },
    ]
    if DATA_PREP.en_tokens > 0:
        spec.append({
            "bucket": "en_dev",
            "repo": DATA_PREP.en_repo,
            "config": DATA_PREP.en_config,
            "tokens": DATA_PREP.en_tokens,
            "filename": "en_train.bin",
            "dev_filename": "en_dev.bin",
            "dev_tokens": DATA_PREP.dev_tokens_per_lang,
            "language": "en",
        })

    from fastapi import HTTPException
    task_id = uuid.uuid4().hex[:12]
    with _TASK_LOCK:
        _TASKS[task_id] = _new_task_state(task_id, spec, kind="v0")
        _ACTIVE_TASK_ID = task_id

    output_dir = _PROJECT_ROOT / DATA_PREP.output_dir
    import prepare_data  # type: ignore[import-not-found]

    def _on_progress(progress) -> None:
        _set_state(task_id, progress.as_dict())

    def _runner() -> None:
        global _ACTIVE_TASK_ID
        try:
            prepare_data.prepare_all(spec, output_dir, cb=_on_progress)
        except Exception as exc:  # noqa: BLE001 — never crash the server thread silently
            with _TASK_LOCK:
                _TASKS[task_id]["phase"] = "error"
                _TASKS[task_id]["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            with _TASK_LOCK:
                # Only clear active pointer if it still points to us.
                if _ACTIVE_TASK_ID == task_id:
                    _ACTIVE_TASK_ID = None

    threading.Thread(target=_runner, daemon=True, name=f"prep-{task_id}").start()
    return {"task_id": task_id, "reused": False, "state": _TASKS[task_id]}


@router.get("/prepare/status")
def prepare_status(task_id: str = Query(...)) -> dict[str, Any]:
    with _TASK_LOCK:
        state = _TASKS.get(task_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"task_id={task_id} not found")
        snapshot = deepcopy(state)
    # Recompute wall-clock so the UI keeps ticking even while we're stuck on
    # something blocking (e.g. HF dataset cold-start). The terminal phases
    # already have a frozen final elapsed; preserve those.
    if snapshot["phase"] not in ("done", "error"):
        snapshot["elapsed_s"] = round(time.time() - snapshot["started_at"], 1)
    return snapshot


@router.get("/prepare/active")
def prepare_active() -> dict[str, Any]:
    """Return the currently active task id (if any), so the client can pick it
    up after a page refresh without re-POSTing /start."""
    with _TASK_LOCK:
        return {"active_task_id": _ACTIVE_TASK_ID}


@router.post("/prepare_v1/start")
async def prepare_v1_start() -> dict[str, Any]:
    """Faz 13.B — V1 bucket tokenizer (tr_long, code).

    `mind.config.V1_DATA_PREP` defaults to None for both repos; in that
    state we return 501 so the UI can disable the button with a clear
    tooltip ("yapılandırılmadı"). When at least one V1 repo is configured,
    we build a spec for whichever ones are present and reuse the same
    streaming pipeline as V0 prep. The synthetic `recall` bucket is not
    handled here — it has its own (future) generator path.
    """
    global _ACTIVE_TASK_ID
    from fastapi import HTTPException
    from mind.config import V1_DATA_PREP, DATA_PREP

    if not (V1_DATA_PREP.tr_long_repo or V1_DATA_PREP.code_repo):
        raise HTTPException(
            status_code=501,
            detail=(
                "V1 sources not configured in mind/config.py — "
                "set V1_DATA_PREP.tr_long_repo and/or code_repo first."
            ),
        )

    with _TASK_LOCK:
        if _ACTIVE_TASK_ID is not None:
            existing = _TASKS.get(_ACTIVE_TASK_ID, {})
            if existing.get("phase") in ("queued", "streaming"):
                if existing.get("kind") == "v1":
                    return {"task_id": _ACTIVE_TASK_ID, "reused": True, "state": existing}
                raise HTTPException(
                    status_code=409,
                    detail=f"another prep task is running (kind={existing.get('kind')})",
                )

    spec: list[dict[str, Any]] = []
    if V1_DATA_PREP.tr_long_repo:
        spec.append({
            "bucket": "tr_long",
            "repo": V1_DATA_PREP.tr_long_repo,
            "config": V1_DATA_PREP.tr_long_config,
            "tokens": V1_DATA_PREP.tr_long_tokens,
            "filename": "tr_long.bin",
            "language": "tr",
        })
    if V1_DATA_PREP.code_repo:
        spec.append({
            "bucket": "code",
            "repo": V1_DATA_PREP.code_repo,
            "config": V1_DATA_PREP.code_config,
            "tokens": V1_DATA_PREP.code_tokens,
            "filename": "code.bin",
            "language": "en",
        })

    task_id = uuid.uuid4().hex[:12]
    with _TASK_LOCK:
        _TASKS[task_id] = _new_task_state(task_id, spec, kind="v1")
        _ACTIVE_TASK_ID = task_id

    output_dir = _PROJECT_ROOT / DATA_PREP.output_dir
    import prepare_data  # type: ignore[import-not-found]

    def _on_progress(progress) -> None:
        _set_state(task_id, progress.as_dict())

    def _runner() -> None:
        global _ACTIVE_TASK_ID
        try:
            prepare_data.prepare_all(spec, output_dir, cb=_on_progress)
        except Exception as exc:  # noqa: BLE001
            with _TASK_LOCK:
                _TASKS[task_id]["phase"] = "error"
                _TASKS[task_id]["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            with _TASK_LOCK:
                if _ACTIVE_TASK_ID == task_id:
                    _ACTIVE_TASK_ID = None

    threading.Thread(target=_runner, daemon=True, name=f"prep-v1-{task_id}").start()
    return {"task_id": task_id, "reused": False, "state": _TASKS[task_id]}


@router.get("/prepare_v1/config")
async def prepare_v1_config() -> dict[str, Any]:
    """Surface V1 preset state so the UI can show a configured/unconfigured chip."""
    from mind.config import V1_DATA_PREP
    return {
        "tr_long": {
            "configured": V1_DATA_PREP.tr_long_repo is not None,
            "repo": V1_DATA_PREP.tr_long_repo,
            "tokens": V1_DATA_PREP.tr_long_tokens,
        },
        "code": {
            "configured": V1_DATA_PREP.code_repo is not None,
            "repo": V1_DATA_PREP.code_repo,
            "tokens": V1_DATA_PREP.code_tokens,
        },
        "recall": {
            "configured": False,
            "reason": "synthetic — needs dedicated NIAH+QA generator",
        },
    }


@router.get("/corpora")
def list_corpora() -> dict[str, Any]:
    """List discovered tokenized buckets on disk."""
    from mind.data.corpus import discover_corpora

    output_dir = _PROJECT_ROOT / "data" / "tokenized"
    info = discover_corpora(output_dir)
    return {
        "buckets": {
            name: {
                "path": str(c.path),
                "n_tokens": c.n_tokens,
                "size_mb": round(c.size_mb, 2),
            }
            for name, c in info.items()
        },
        "output_dir": str(output_dir),
    }
