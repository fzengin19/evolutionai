"""Joint-regime trainer for the Phase-0 lego docking pilot.

The production ``probe`` entry point is intentionally island-hardwired.  This
experiment therefore owns this small adapter for the ``joint`` arm: it drives
the existing ``TrainLoopImpl`` directly after the caller has made every base
and arm parameter trainable.  The adapter uses the same corpus, batch size,
SF-NorMuon optimizer instance, data-order seed, and one-step segment cadence
as the island path.  The deliberate regime difference is only the backward
scope: joint training uses the normal full-network autograd path, while island
training uses ``island_start_idx`` to run the frozen prefix without a graph.

The caller supplies the already-configured optimizer and loss/guard objects,
so no alternate optimizer policy or engine modification is introduced here.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from evolutionai.training.loop import TrainLoopImpl, per_block_grad_rms


@dataclass(frozen=True)
class JointTrainResult:
    """Telemetry returned after driving the requested joint steps."""

    steps_completed: int
    status: str
    island_grad_rms_series: list[float | None]
    blend_mask_series: list[float] | None


def train_joint(
    *,
    net: Any,
    corpus: Any,
    optimizer: Any,
    loss_fn: Any,
    grad_guard: Any,
    device: str,
    steps: int,
    data_seed: int,
    perf_fast: bool,
    mask_reader: Callable[[], float | None] | None = None,
) -> JointTrainResult:
    """Drive ``TrainLoopImpl`` in the all-parameters-trainable regime."""
    for parameter in net.parameters():
        parameter.requires_grad_(True)
        parameter.grad = None

    loop = TrainLoopImpl(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=None,
        loss_fn=loss_fn,
        grad_guard=grad_guard,
        device=device,
        island_start_idx=-1,
        perf_fast=bool(perf_fast),
        # MUST match the island path (probe.py:199 builds TrainLoopImpl with
        # checkpoint_blocks=False), or the regimes differ in more than
        # backward scope, which is what this module's docstring promises.
        # Gradient checkpointing recomputes activations -- an extra forward
        # pass per step -- while compute_realized_flops() models
        # `forward + 4*backward_macs` with NO recompute term. Turning this on
        # silently under-reports joint train FLOPs, and FLOPs are half of the
        # pilot's cost vector.
        checkpoint_blocks=False,
    )
    # This is a fresh RNG object for the data-order stream. Parameter
    # initialization is seeded separately by the caller before construction.
    loop._rng = np.random.default_rng(int(data_seed))

    grad_series: list[float | None] = []
    mask_series: list[float] | None = [] if mask_reader is not None else None
    mask_reader_fn = mask_reader
    status = "completed"
    completed = 0
    for _step_index in range(int(steps)):
        try:
            segment = loop.run_segment(steps=1)
        except Exception as exc:  # the caller writes this cell as censored
            status = f"failed: {type(exc).__name__}: {exc}"
            break
        if int(segment.steps_used) != 1:
            status = "incomplete_segment"
            break
        completed += 1
        if bool(getattr(grad_guard, "nonfinite_seen", False)):
            status = "non_finite_training"
            break
        rms, _counts = per_block_grad_rms(net.blocks)
        grad_series.append(rms[-1] if rms else None)
        if mask_series is not None:
            if mask_reader_fn is None:
                raise RuntimeError("mask reader disappeared during joint training")
            value = mask_reader_fn()
            if value is None:
                mask_series.append(float("nan"))
            else:
                mask_series.append(float(value))

    if mask_series is not None and any(not np.isfinite(value) for value in mask_series):
        status = "failed: non-finite blend mask telemetry"
        mask_series = [value for value in mask_series if np.isfinite(value)]
    return JointTrainResult(
        steps_completed=int(completed),
        status=str(status),
        island_grad_rms_series=grad_series,
        blend_mask_series=mask_series,
    )


__all__ = ["JointTrainResult", "train_joint"]
