from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from evolutionai.core.errors import SnapshotError
from evolutionai.core.interfaces.checkpoint import CheckpointStore
from evolutionai.core.types.records import ArchitectureRecord
from evolutionai.runtime.atomic_io import atomic_write

if TYPE_CHECKING:
    from torch.optim import Optimizer

try:
    torch.serialization.add_safe_globals([ArchitectureRecord])
except (AttributeError, RuntimeError):
    pass


def _tree_to_cpu(obj: Any) -> Any:
    """Recursively copy every tensor in a state tree to CPU (plan F0-3).

    sf_normuon's per-param state (x/y/z/m/v) is ~2-3x the model size; a
    GPU-side duplicate during ``torch.save`` would spike peak VRAM days
    into the long run. Streaming each tensor through ``.detach().cpu()``
    keeps the save VRAM-flat; ``Optimizer.load_state_dict`` casts the
    tensors back to the parameters' device on restore.
    """
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _tree_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        seq = [_tree_to_cpu(v) for v in obj]
        return type(obj)(seq) if isinstance(obj, tuple) else seq
    return obj


class AtomicCheckpointStore(CheckpointStore):
    """Atomic write (temp-file + fsync + rename) checkpoint store.

    Uses ``torch.save`` / ``torch.load(weights_only=True)`` so the
    on-disk payload cannot execute arbitrary code via ``__reduce__``
    even if the checkpoint file is attacker-controlled. Plan section
    3.6 invariant #5: temp file + fsync + atomic rename — a crash
    mid-write never leaves a partial destination file.
    """

    def save(
        self,
        path: Path,
        net: Any,
        optim: Optimizer,
        scaler: Any,
        step: int,
        extra: dict,
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = getattr(net, "architecture_record", None)
        arch_payload = record() if callable(record) else None
        scaler_state: Any = None
        if scaler is not None:
            scaler_state = scaler.state_dict() if hasattr(scaler, "state_dict") else None
        payload: dict[str, Any] = {
            "step": int(step),
            "net_state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "optim_state": (
                _tree_to_cpu(optim.state_dict()) if optim is not None else {}
            ),
            "scaler_state": scaler_state,
            "arch": arch_payload,
            "extra": dict(extra) if extra else {},
        }
        # Atomic + durable: temp -> fsync(file) -> replace -> fsync(parent dir).
        # The parent-dir fsync (added via the shared helper) makes the rename itself
        # crash-durable, not just the file content.
        with atomic_write(path) as fh:
            torch.save(payload, fh)
        return path

    def load(
        self,
        path: Path,
        net: Any,
        optim: Optimizer | None = None,
        scaler: Any = None,
    ) -> dict:
        path = Path(path)
        with path.open("rb") as fh:
            payload = torch.load(fh, weights_only=True, map_location="cpu")
        saved_arch = payload.get("arch")
        record_method = getattr(net, "architecture_record", None)
        if callable(record_method) and saved_arch is not None:
            live_arch = record_method()
            for field in (
                "dim",
                "n_blocks",
                "n_heads",
                "head_dim",
                "vocab_size",
                "factorized_emb_rank",
            ):
                live_v = getattr(live_arch, field, None)
                saved_v = getattr(saved_arch, field, None)
                if live_v is not None and saved_v is not None and int(live_v) != int(saved_v):
                    raise SnapshotError(
                        f"architecture mismatch: live.{field}={live_v} != saved.{field}={saved_v}"
                    )
        saved_state = payload.get("net_state", {})
        try:
            net.load_state_dict(saved_state, strict=True)
        except RuntimeError as exc:
            raise SnapshotError(
                f"state_dict mismatch: {exc}"
            ) from exc
        if optim is not None and "optim_state" in payload:
            optim.load_state_dict(payload["optim_state"])
        if scaler is not None and payload.get("scaler_state") is not None:
            scaler.load_state_dict(payload["scaler_state"])
        return {
            "step": payload.get("step", 0),
            "extra": payload.get("extra", {}),
        }
