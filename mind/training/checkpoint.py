"""Atomic checkpoint save/load.

Write to `<path>.tmp`, fsync, then rename to `<path>` — guarantees that a
partially-written file is never observed by the loader (key for crash safety).

Each checkpoint stores: model state, optimizer state, scaler state, current
step, training config snapshot, and a JSON sidecar with metrics history.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(
    path: Path | str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    step: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a checkpoint; return the final path."""
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_suffix(final.suffix + ".tmp")
    extra_payload = dict(extra or {})
    arch = _capture_model_architecture(model)
    if _needs_architecture_record(model):
        if not isinstance(arch, dict):
            raise ValueError("failed to capture required model_architecture")
        extra_payload["model_architecture"] = arch

    payload = {
        "step": int(step),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "extra": _serializable(extra_payload),
    }
    torch.save(payload, tmp)
    # Force write to disk before rename.
    with open(tmp, "rb") as fp:
        os.fsync(fp.fileno())
    os.replace(tmp, final)
    return final


def _capture_model_architecture(model: torch.nn.Module) -> dict[str, Any] | None:
    """Capture enough MindModel structure to rebuild before state_dict load."""
    if not _needs_architecture_record(model):
        return None

    from mind.model.block import Block
    from mind.model.masked_block import MaskedBlock
    from mind.mutations._shape import infer_block_shape

    layers: list[dict[str, Any]] = []
    cross_connections = getattr(model, "cross_connections", None)
    for i, raw_block in enumerate(model.blocks):
        block = raw_block.new if isinstance(raw_block, MaskedBlock) else raw_block
        if not isinstance(block, Block):
            return None
        cfg = dict(block.kuark_config)
        if cross_connections is not None and i < len(cross_connections):
            cfg["cross_layer"] = _cross_kind(cross_connections[i], cfg.get("cross_layer", "none"))
        shape = infer_block_shape(block, model)
        layers.append({
            "index": i,
            "kuark_config": cfg,
            "shape": {
                "dim": int(shape["dim"]),
                "n_heads": int(shape["n_heads"]),
                "head_dim": int(shape["head_dim"]),
                "ffn_hidden": int(shape["ffn_hidden"]),
                "max_seq_len": int(shape["max_seq_len"]),
                "n_layers_hint": int(shape.get("n_layers_hint", len(model.blocks))),
            },
        })

    return {
        "model_type": type(model).__name__,
        "vocab_size": int(getattr(model, "vocab_size", 0)),
        "dim": int(getattr(model, "dim", 0)),
        "max_seq_len": int(getattr(model, "max_seq_len", 0)),
        "tied_embeddings": bool(getattr(model, "tied_embeddings", True)),
        "n_layers": len(layers),
        "kuark_summary": model.kuark_summary(),
        "layers": layers,
    }


def _cross_kind(module: Any, default: str = "none") -> str:
    if hasattr(module, "new"):
        module = module.new
    return str(getattr(module, "kuark_kind", default))


def _rebuild_model_architecture(
    model: torch.nn.Module,
    architecture: dict[str, Any],
) -> None:
    """Rebuild MindModel block/cross modules from checkpoint architecture."""
    layers = architecture.get("layers") or []
    if not layers or not hasattr(model, "blocks"):
        return

    from torch import nn
    from mind.model.block import Block
    from mind.model.cross_layer import build_cross_connection

    device = _first_param_device(model)
    rebuilt_blocks = []
    rebuilt_cross = []
    n_layers = len(layers)
    for item in layers:
        cfg = dict(item.get("kuark_config") or {})
        shape = dict(item.get("shape") or {})
        block = Block(
            dim=int(shape["dim"]),
            n_heads=int(shape["n_heads"]),
            head_dim=int(shape["head_dim"]),
            ffn_hidden=int(shape["ffn_hidden"]),
            max_seq_len=int(shape["max_seq_len"]),
            position_kind=str(cfg["position"]),
            attention_kind=str(cfg["attention"]),
            ffn_kind=str(cfg["ffn"]),
            norm_kind=str(cfg["norm"]),
            cross_layer_kind=str(cfg.get("cross_layer", "none")),
            n_layers_hint=int(shape.get("n_layers_hint", n_layers)),
            layer_idx=int(item.get("index", len(rebuilt_blocks))),
        )
        cross = build_cross_connection(
            str(cfg.get("cross_layer", "none")),
            dim=int(shape["dim"]),
            layer_idx=int(item.get("index", len(rebuilt_blocks))),
        )
        if device is not None:
            block = block.to(device)
            cross = cross.to(device)
        rebuilt_blocks.append(block)
        rebuilt_cross.append(cross)

    model.blocks = nn.ModuleList(rebuilt_blocks)
    if hasattr(model, "cross_connections"):
        model.cross_connections = nn.ModuleList(rebuilt_cross)


def _first_param_device(module: torch.nn.Module):
    for p in module.parameters():
        return p.device
    return None


def preload_model(
    path: Path | str,
    model: torch.nn.Module,
    map_location: str | torch.device = "cuda",
    topology_prune_gate_threshold: float | None = None,
) -> dict[str, Any]:
    """Load checkpoint payload, rebuild model architecture, then load weights."""
    payload = torch.load(str(path), map_location=map_location, weights_only=False)
    architecture = (payload.get("extra") or {}).get("model_architecture")
    if _needs_architecture_record(model):
        if not isinstance(architecture, dict):
            raise ValueError("checkpoint missing required model_architecture")
        _rebuild_model_architecture(model, architecture)
    model.load_state_dict(payload["model"])
    _simplify_loaded_topology(model, topology_prune_gate_threshold)
    return payload


def _needs_architecture_record(model: torch.nn.Module) -> bool:
    return hasattr(model, "blocks") and hasattr(model, "kuark_summary")


def load_optimizer_from_payload(
    payload: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    """Load optimizer and scaler state from an already-loaded payload."""
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])


def load_checkpoint(
    path: Path | str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Load a checkpoint; restore model + (optionally) optimizer/scaler in place.

    If mutations changed model structure, the caller should rebuild the optimizer
    after `preload_model` and before `load_optimizer_from_payload`.
    """
    payload = preload_model(path, model, map_location)
    load_optimizer_from_payload(payload, optimizer, scaler)
    return {
        "step": int(payload.get("step", 0)),
        "extra": payload.get("extra", {}),
    }


def _simplify_loaded_topology(
    model: torch.nn.Module,
    topology_prune_gate_threshold: float | None,
) -> None:
    threshold = topology_prune_gate_threshold
    if threshold is None:
        try:
            from mind.config import SELECTION
            threshold = SELECTION.topology_prune_gate_threshold
        except Exception:
            threshold = 0.0
    if float(threshold) <= 0.0:
        return
    from mind.model.cross_layer import simplify_cross_connections

    simplify_cross_connections(model, gate_threshold=float(threshold))


def load_sm_state(ckpt_extra: dict[str, Any]):
    """Reconstruct EngineSMState from a checkpoint's `extra` dict.

    Any in-flight tournament is discarded on resume. Tournament index and
    winner history are preserved so sampling resumes coherently.
    """
    from mind.training.state_machine import EngineSMState, resume_to_steady

    sm_dict = (ckpt_extra or {}).get("sm_state") or {}
    state = EngineSMState.from_dict(sm_dict)
    return resume_to_steady(state)


def save_metrics_sidecar(path: Path | str, metrics: dict[str, Any]) -> None:
    """Write a small JSON next to the checkpoint with metrics history."""
    p = Path(path).with_suffix(".json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_serializable(metrics), indent=2, ensure_ascii=False))


def _serializable(obj: Any) -> Any:
    """Best-effort conversion of dataclasses / tensors to JSON-friendly types."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, dict):
        return {str(k): _serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serializable(x) for x in obj]
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    return obj
