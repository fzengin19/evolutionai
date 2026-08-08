"""SHARED batch plan for A/B runs and sweeps (autofit plan FA-3).

Per-arm VRAM fills would poison a comparison: micro-batch is a
gradient-noise confound that can flip which arm wins. The rule is
therefore ONE plan for every arm, sized by the MOST memory-hungry arm:
each arm is probed through the central engine
(``wiring.autofit_batch_plan`` -- observationally pure, real-optimizer
resident measurement) and the smallest fitting micro-batch wins. The
returned plan object is applied verbatim to every arm; nothing about it
may vary per arm (CRN-fair + VRAM-max). The eta sweep sizes its four
arms through this helper.

Lives under ``experiments/`` by design: A/B sizing is harness policy,
not engine behaviour (one-way import: experiments -> evolutionai).
"""

from __future__ import annotations

from typing import Any

from evolutionai.core.types.records import BatchPlan
from evolutionai.orchestration.wiring import autofit_batch_plan
from evolutionai.training.batch_policy import build_batch_plan

__all__ = ["shared_batch_plan"]


def shared_batch_plan(
    arms: list[tuple[Any, Any]],
    *,
    seq_len: int,
    perf_fast: bool,
    device: str,
    target_vram_gb: float | None = None,
    target_tokens: int | None = None,
    micro_batch_high: int | None = None,
) -> BatchPlan:
    """Probe every arm, return the ONE plan every arm must use.

    ``arms`` is a list of ``(net, optimizer_factory)`` pairs -- one per
    A/B arm, each with the optimizer that arm will REALLY train with
    (the probe's footprint must match the run's). Identical arms still
    probe identically (the engine is deterministic given the same free
    VRAM), so passing all arms is always safe; when arms differ in size
    the heaviest arm bounds the plan.

    ``target_tokens``: the fixed effective batch every arm must see.
    ``None`` means pure fill at the shared micro-batch (accum 1).

    Raises ``ValueError`` on an empty arm list and propagates the
    engine's ``RuntimeError`` when any arm cannot fit even
    ``micro_batch=1`` (FA-4: that A/B is an invalid run).
    """
    if not arms:
        raise ValueError("shared_batch_plan: need at least one arm to size")
    micro_batches: list[int] = []
    for net, optimizer_factory in arms:
        plan = autofit_batch_plan(
            net,
            optimizer_factory=optimizer_factory,
            seq_len=int(seq_len),
            perf_fast=bool(perf_fast),
            device=str(device),
            target_vram_gb=target_vram_gb,
            micro_batch_high=micro_batch_high,
        )
        micro_batches.append(int(plan.micro_batch))
    shared_micro = min(micro_batches)
    return build_batch_plan(
        target_tokens=(
            int(target_tokens) if target_tokens
            else shared_micro * int(seq_len)
        ),
        micro_batch=shared_micro,
        seq_len=int(seq_len),
    )
