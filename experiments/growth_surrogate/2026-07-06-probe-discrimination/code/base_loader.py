"""M1 -- base loader (offline, CPU). Load a trained base snapshot into a fresh
``build_base_network`` shell and compute its fixed-val loss, proving a complete
and deterministic load before anything is built on top of it.

This module NEVER hooks the live training loop: it reads a persisted checkpoint
(written atomically by ``AtomicCheckpointStore``) and evaluates offline. It may
import ``evolutionai`` freely (experiment-lane orchestration side).
"""
from __future__ import annotations

from pathlib import Path

from evolutionai.config.base_run import BASE_RUN_SPEC, BaseRunSpec
from evolutionai.data.corpus import MemmapCorpus
from evolutionai.orchestration.wiring import build_base_network
from evolutionai.training.checkpoint import AtomicCheckpointStore
from evolutionai.training.fixed_val_stream import FixedValStream
from evolutionai.training.losses import CrossEntropyLoss

DATA_DIR = Path("data")
DEV_BIN_NAME = "dev.bin"
CLOSING_CKPT_NAME = "ckpt.pt"


def _step_of(path: Path) -> int:
    """Parse the integer step out of ``ckpt_step_<010d>.pt`` (-1 if unparseable)."""
    try:
        return int(path.stem.rsplit("_", 1)[-1])
    except (ValueError, IndexError):
        return -1


def resolve_base_ckpt(ckpt_dir: Path | str) -> Path:
    """Return THE base snapshot to grow from, single-base and deterministic:

    1. the highest PARSED step among ``ckpt_step_*.pt`` (not lexicographic);
    2. else the closing ``ckpt.pt`` (the run's stop snapshot).

    Raises ``FileNotFoundError`` if the directory holds no base checkpoint.
    """
    ckpt_dir = Path(ckpt_dir)
    periodic = list(ckpt_dir.glob("ckpt_step_*.pt"))
    if periodic:
        return max(periodic, key=_step_of)
    closing = ckpt_dir / CLOSING_CKPT_NAME
    if closing.exists():
        return closing
    raise FileNotFoundError(f"no base checkpoint in {ckpt_dir}")


def load_base(
    ckpt_path: Path | str, spec: BaseRunSpec = BASE_RUN_SPEC, *, device: str = "cpu"
):
    """Return ``(net, extra)`` for a persisted base checkpoint.

    ``net`` is a fresh ``build_base_network(spec)`` shell with the checkpoint's
    weights loaded (arch fields validated by the store); ``extra`` is the
    checkpoint's extra payload (carries ``val_stream``, ``sampler_state``, batch
    plan, etc.). No optimizer / scaler is loaded -- M1 only proves the net loads.
    """
    net = build_base_network(spec)
    store = AtomicCheckpointStore()
    # ``load`` returns {"step", "extra": {...}, ...}; the real checkpoint extra
    # (val_stream, sampler_state, rng, batch_plan) is the nested "extra".
    restored = store.load(path=Path(ckpt_path), net=net, optim=None, scaler=None)
    extra = dict(restored.get("extra", {}))
    extra.setdefault("step", restored.get("step"))
    net = net.to(device).eval()
    return net, extra


def eval_fixed_val(
    net, extra: dict, spec: BaseRunSpec = BASE_RUN_SPEC, *, device: str = "cpu"
) -> float:
    """Fixed-val loss of ``net`` on the checkpoint's OWN stored val stream.

    Reconstructs the exact ``FixedValStream`` from ``extra['val_stream']`` over a
    read-only dev corpus, so the number is directly comparable to the val the run
    recorded. ``perf_fast=False`` -- the fused-CE kernel is GPU-only; the plain
    forward is numerically equivalent within val tolerance and CPU-safe.
    """
    payload = extra.get("val_stream")
    if payload is None:
        raise ValueError("checkpoint 'extra' has no 'val_stream' -- cannot eval")
    dev = MemmapCorpus(DATA_DIR / DEV_BIN_NAME, vocab_size=spec.vocab_size)
    dev.set_seq_len(int(spec.seq_len))
    stream = FixedValStream.from_payload(dev, payload)
    return float(
        stream.evaluate(net, loss_fn=CrossEntropyLoss(), device=device, perf_fast=False)
    )
