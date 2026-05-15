"""Best-effort startup prefetch of HF datasets + tokenizer.

The HF streaming "cold start" (resolve repo → download metadata → download
first shard) is what makes the very first "Veri Hazırla" click feel slow.
By kicking off the same work in a background thread at server boot, the
shards are already cached by the time the user actually clicks the button.

Failures here are non-fatal — the user-triggered prep does the same work
again, just slower.

Exposes a small state dict so the UI can surface "datasetler ısınıyor…"
hints if the warmup hasn't finished yet.
"""
from __future__ import annotations

import threading
import time
from typing import Any


_STATE_LOCK = threading.Lock()
_STATE: dict[str, Any] = {
    "phase": "idle",          # idle | warming | done | error
    "started_at": 0.0,
    "finished_at": 0.0,
    "datasets": {},           # {key: {"phase": "warming"|"done"|"error", "error": ...}}
    "tokenizer_warm": False,
}


def warmup_state() -> dict[str, Any]:
    with _STATE_LOCK:
        return {
            **_STATE,
            "datasets": dict(_STATE["datasets"]),
            "elapsed_s": (
                round(time.time() - _STATE["started_at"], 1)
                if _STATE["phase"] == "warming" else
                round(_STATE.get("finished_at", _STATE["started_at"]) - _STATE["started_at"], 1)
                if _STATE["started_at"] else 0.0
            ),
        }


def _set_dataset(key: str, **fields) -> None:
    with _STATE_LOCK:
        cur = _STATE["datasets"].setdefault(key, {})
        cur.update(fields)


def _warm_one(key: str, repo: str, config: str | None) -> None:
    _set_dataset(key, phase="warming")
    try:
        from datasets import load_dataset
        kwargs = {"split": "train", "streaming": True}
        if config:
            ds = load_dataset(repo, config, **kwargs)
        else:
            ds = load_dataset(repo, **kwargs)
        # Pull a single sample to force the first shard download.
        it = iter(ds)
        _ = next(it, None)
        _set_dataset(key, phase="done")
    except Exception as exc:  # noqa: BLE001
        _set_dataset(key, phase="error", error=f"{type(exc).__name__}: {exc}")


def _warm_tokenizer() -> None:
    try:
        from mind.data.tokenizer import load_tokenizer
        load_tokenizer()
        with _STATE_LOCK:
            _STATE["tokenizer_warm"] = True
    except Exception:
        # Non-fatal; the tokenizer will load on first use.
        pass


def _warm_blocking() -> None:
    """Body of the warmup thread — opens every DATA_PREP source and tokenizer."""
    from mind.config import DATA_PREP

    with _STATE_LOCK:
        _STATE["phase"] = "warming"
        _STATE["started_at"] = time.time()
        _STATE["datasets"] = {}

    threads = []
    sources = [
        ("tr", DATA_PREP.tr_repo, DATA_PREP.tr_config),
        ("en", DATA_PREP.en_repo, DATA_PREP.en_config),
    ]
    for key, repo, cfg in sources:
        t = threading.Thread(
            target=_warm_one, args=(key, repo, cfg), daemon=True, name=f"warm-{key}"
        )
        t.start()
        threads.append(t)

    tok_t = threading.Thread(target=_warm_tokenizer, daemon=True, name="warm-tok")
    tok_t.start()
    threads.append(tok_t)

    for t in threads:
        t.join()

    with _STATE_LOCK:
        _STATE["finished_at"] = time.time()
        all_ok = all(
            d.get("phase") == "done" for d in _STATE["datasets"].values()
        )
        _STATE["phase"] = "done" if all_ok else "error"


def kick_off() -> None:
    """Spawn the warmup thread (non-blocking). Call at app startup."""
    threading.Thread(target=_warm_blocking, daemon=True, name="warmup").start()
