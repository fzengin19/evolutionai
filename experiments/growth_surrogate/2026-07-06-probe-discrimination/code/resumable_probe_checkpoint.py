"""Atomic, integrity-checked state for continuing a growth probe.

The payload is intentionally state-based rather than a pickled model object.
That keeps the checkpoint portable across a fresh base reconstruction and makes
the pieces that determine exact continuation auditable.
"""
from __future__ import annotations

import copy
import hashlib
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch


FORMAT_VERSION = 1


def _sha256(value: Any) -> str:
    """Hash state contents deterministically across a save/load round-trip."""
    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            tensor = item.detach().to(device="cpu").contiguous()
            digest.update(b"tensor:")
            digest.update(str(tensor.dtype).encode("utf-8"))
            digest.update(repr(tuple(tensor.shape)).encode("utf-8"))
            digest.update(tensor.numpy().tobytes())
            return
        if isinstance(item, np.ndarray):
            array = np.ascontiguousarray(item)
            digest.update(b"ndarray:")
            digest.update(str(array.dtype).encode("utf-8"))
            digest.update(repr(tuple(array.shape)).encode("utf-8"))
            digest.update(array.tobytes())
            return
        if isinstance(item, dict):
            digest.update(b"dict:")
            for key in sorted(item, key=lambda value: repr(value)):
                update(key)
                update(item[key])
            return
        if isinstance(item, (list, tuple)):
            digest.update(b"sequence:")
            digest.update(struct.pack("!Q", len(item)))
            for value in item:
                update(value)
            return
        if item is None:
            digest.update(b"none")
            return
        digest.update(type(item).__qualname__.encode("utf-8"))
        digest.update(repr(item).encode("utf-8"))

    update(value)
    return digest.hexdigest()


def _rng_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "torch_cpu": torch.get_rng_state().clone(),
        "numpy": copy.deepcopy(np.random.get_state()),
    }
    if torch.cuda.is_available():
        snapshot["torch_cuda"] = [state.clone() for state in torch.cuda.get_rng_state_all()]
    else:
        snapshot["torch_cuda"] = None
    return snapshot


def _sampler_snapshot(sampler: Any) -> dict[str, Any] | None:
    getter = getattr(sampler, "get_sampler_state", None)
    if sampler is None or not callable(getter):
        return None
    state = getter()
    if not isinstance(state, dict):
        raise TypeError("sampler.get_sampler_state() must return a dict")
    return copy.deepcopy(state)


def _state_dict_or_none(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    getter = getattr(value, "state_dict", None)
    if not callable(getter):
        raise TypeError("checkpoint state object must expose state_dict()")
    return copy.deepcopy(getter())


def _payload(
    *,
    model: torch.nn.Module,
    optimizer: Any,
    scheduler: Any,
    sampler: Any,
    loop_rng_state: dict[str, Any] | None,
    step: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    if int(step) < 0:
        raise ValueError(f"checkpoint step must be non-negative, got {step}")
    if not isinstance(metadata, dict):
        raise TypeError("checkpoint metadata must be a dict")
    return {
        "format_version": FORMAT_VERSION,
        "step": int(step),
        "model_state": copy.deepcopy(model.state_dict()),
        "optimizer_state": _state_dict_or_none(optimizer),
        "scheduler_state": _state_dict_or_none(scheduler),
        "sampler_state": _sampler_snapshot(sampler),
        "loop_rng_state": copy.deepcopy(loop_rng_state),
        "process_rng_state": _rng_snapshot(),
        "metadata": copy.deepcopy(metadata),
    }


def save_resumable_checkpoint(
    path: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: Any,
    scheduler: Any = None,
    sampler: Any = None,
    loop_rng_state: dict[str, Any] | None = None,
    step: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Save an atomic checkpoint and return its audit metadata.

    The returned dictionary is metadata only; tensors remain in the file. The
    integrity hash covers the complete state payload before the hash field is
    added, preventing a circular hash.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = _payload(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        loop_rng_state=loop_rng_state,
        step=step,
        metadata=metadata,
    )
    digest = _sha256(payload)
    # Keep the historical top-level fields for read-only tools that only verify
    # the old N1000 artifact shape. The nested payload is the authoritative,
    # resumable representation.
    envelope = {
        "payload": payload,
        "integrity_sha256": digest,
        "candidate_id": metadata.get("candidate_id"),
        "n_steps": int(step),
        "base_ckpt": metadata.get("base_ckpt"),
        "state_dict": payload["model_state"],
    }

    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(envelope, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return {
        "format_version": FORMAT_VERSION,
        "step": int(step),
        "integrity_sha256": digest,
        "metadata": copy.deepcopy(metadata),
    }


def _load_envelope(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    envelope = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(envelope, dict) or "payload" not in envelope:
        raise ValueError("invalid resumable checkpoint envelope")
    payload = envelope["payload"]
    expected = envelope.get("integrity_sha256")
    if not isinstance(payload, dict) or not isinstance(expected, str):
        raise ValueError("invalid resumable checkpoint payload")
    actual = _sha256(payload)
    if actual != expected:
        raise ValueError(
            f"checkpoint integrity mismatch: expected {expected}, got {actual}"
        )
    if int(payload.get("format_version", -1)) != FORMAT_VERSION:
        raise ValueError(
            f"unsupported checkpoint format {payload.get('format_version')!r}"
        )
    return payload


def _restore_process_rng(snapshot: dict[str, Any]) -> None:
    torch.set_rng_state(snapshot["torch_cpu"])
    np.random.set_state(snapshot["numpy"])
    cuda_states = snapshot.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_states)


def load_resumable_checkpoint(
    path: Path | str,
    *,
    model: torch.nn.Module,
    optimizer: Any,
    scheduler: Any = None,
    sampler: Any = None,
    loop: Any = None,
) -> dict[str, Any]:
    """Validate and restore a checkpoint into already-built components."""
    payload = _load_envelope(Path(path))
    model.load_state_dict(payload["model_state"])
    if optimizer is not None:
        state = payload.get("optimizer_state")
        if state is None:
            raise ValueError("checkpoint has no optimizer state for a required optimizer")
        optimizer.load_state_dict(state)
    if scheduler is not None:
        state = payload.get("scheduler_state")
        if state is None:
            raise ValueError("checkpoint has no scheduler state for a required scheduler")
        scheduler.load_state_dict(state)
    sampler_state = payload.get("sampler_state")
    if sampler_state is not None:
        setter = getattr(sampler, "set_sampler_state", None)
        if sampler is None or not callable(setter):
            raise TypeError("checkpoint contains sampler state but sampler cannot restore it")
        setter(copy.deepcopy(sampler_state))
    loop_rng_state = copy.deepcopy(payload.get("loop_rng_state"))
    if loop_rng_state is not None:
        if loop is not None:
            setter = getattr(loop, "set_rng_state", None)
            offsetter = getattr(loop, "set_step_offset", None)
            if not callable(setter) or not callable(offsetter):
                raise TypeError(
                    "checkpoint contains loop state but loop cannot restore RNG/step"
                )
            setter(copy.deepcopy(loop_rng_state))
            offsetter(int(payload["step"]))
    elif loop is not None:
        raise ValueError("loop was supplied but checkpoint has no loop RNG state")
    process_rng = payload.get("process_rng_state")
    if not isinstance(process_rng, dict):
        raise ValueError("checkpoint has no process RNG state")
    _restore_process_rng(process_rng)
    return {
        "format_version": int(payload["format_version"]),
        "step": int(payload["step"]),
        "loop_rng_state": loop_rng_state,
        "metadata": copy.deepcopy(payload["metadata"]),
        "integrity_sha256": _sha256(payload),
    }
