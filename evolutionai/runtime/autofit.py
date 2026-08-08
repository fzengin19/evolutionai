"""Central VRAM auto-fit for SINGLE-CONFIG throughput runs.

``fit_batch_plan`` finds the largest micro-batch that fits a VRAM target
on a given net, measured the SAME way the production peak occurs: with
the REAL optimizer's state RESIDENT during the activation peak (a
two-step measurement). This is the §10.b post-commit probe's algorithm,
exposed as a reusable runtime helper so heavy single-config entrypoints
(``scripts/train.py``, the growth campaign, the profiler) all fill the
GPU instead of leaving it idle.

HARD SCOPE RULE -- read before using:
  * Use this ONLY for single-config throughput runs (one training run,
    profiling, a growth campaign). Filling VRAM via micro-batch raises
    the effective batch, which is fine when there is ONE config.
  * NEVER use it to size a comparative run (an A/B / ablation). There,
    micro-batch is a gradient-noise confound that can flip which arm
    wins -- fill via a bigger MODEL at a FIXED micro-batch instead.
  * ``accum_steps`` is sequential and does NOT raise peak VRAM; it is a
    token-budget knob, not a fill knob.

REPRODUCIBILITY: the probe reads LIVE free VRAM, so the chosen plan
depends on the GPU and current load. Callers that need reproducibility
must PIN the returned ``BatchPlan`` into their run record and re-use the
pinned plan, NOT re-probe on every run.
"""

from __future__ import annotations

import gc
from typing import Any

import torch

from evolutionai.core.types.records import BatchPlan

# SAFE DEFAULTS (autofit plan FA-2). These are the runtime-wide fallback
# values the central engine (``wiring.autofit_batch_plan``) reads when a
# caller does not pass its own. A serious run's authoritative values live
# in that run's frozen spec (e.g. ``BaseRunSpec``) and are PASSED in --
# there is deliberately no equality lock between the two, and NEVER a CLI
# flag.
TARGET_VRAM_GB = 14.0
MICRO_BATCH_HIGH = 256


def _largest_fitting_micro_batch(
    probe: Any, *, low: int, high: int,
) -> int | None:
    """Binary-search the largest micro-batch in ``[low, high]`` the
    ``probe`` accepts (``probe(mb) -> bool``). Returns ``None`` if none
    fit. Monotone assumption: a larger batch needs at least as much VRAM.
    """
    accepted: int | None = None
    lo, hi = int(low), int(high)
    while lo <= hi:
        mid = (lo + hi) // 2
        if probe(mid):
            accepted = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return accepted


def _resident_peak_gb(
    net: Any,
    *,
    micro_batch: int,
    seq_len: int,
    device: str,
    optimizer_factory: Any,
    loss_step_fn: Any,
    new_params: set | None = None,
) -> float:
    """Peak reserved GB at ``micro_batch`` with the REAL optimizer state
    RESIDENT during the measured fwd/bwd (two-step measurement).

    ``loss_step_fn(net, x, y) -> scalar loss Tensor`` composes the
    forward + loss (and any perf_fast / autocast choice). The CALLER owns
    it because forward / loss live in the ``training`` layer, which the
    ``runtime`` layer must NOT import (plan layering contract); injecting
    the step keeps runtime training-free.

    Observational: ``lr=0`` + grad-clear leaves params byte-stable
    (verified for embedding_aware AND sf_normuon); RNG/grad/training are
    restored by the caller's snapshot (here we restore training mode and
    clear grads). Raises ``torch.cuda.OutOfMemoryError`` if the candidate
    does not fit -- the caller treats that as "too big".
    """
    was_training = bool(getattr(net, "training", True))
    probe_optim = None
    try:
        net.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        x = torch.zeros((int(micro_batch), int(seq_len)), dtype=torch.long, device=device)
        y = torch.zeros((int(micro_batch), int(seq_len)), dtype=torch.long, device=device)
        net.train()

        def _one() -> None:
            net.zero_grad(set_to_none=True)
            with torch.enable_grad():
                loss = loss_step_fn(net, x, y)
                loss.backward()
            probe_optim.step()

        if optimizer_factory is None:
            raise ValueError(
                "fit_batch_plan needs an optimizer_factory to probe with the "
                "REAL optimizer state RESIDENT (the whole point of the "
                "two-step measurement); got None. The composition root "
                "injects the production factory -- runtime does not "
                "instantiate a concrete optimizer of its own."
            )
        # ``new_params`` mirrors the REAL run's optimiser footprint: for a
        # §2.5 frozen-base grow the live optimiser covers ONLY the island,
        # so probing with the full optimiser (``None``) would over-estimate
        # the peak and pick too small a batch -- under-filling the VRAM
        # target. Pass the island ids so the probe sizes the SAME footprint
        # the run will use.
        probe_optim = optimizer_factory.build(
            net, lr=0.0, new_params=new_params,
        )
        _one()  # warm: materialize state
        torch.cuda.reset_peak_memory_stats(device)
        _one()  # measured: state resident during the activation peak
        torch.cuda.synchronize(device)
        return torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    finally:
        net.zero_grad(set_to_none=True)
        if hasattr(net, "train"):
            net.train(was_training)
        probe_optim = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def fit_batch_plan(
    net: Any,
    *,
    target_vram_gb: float,
    seq_len: int,
    device: str,
    loss_step_fn: Any,
    optimizer_factory: Any = None,
    new_params: set | None = None,
    micro_batch_high: int = MICRO_BATCH_HIGH,
    min_micro_batch: int = 1,
    target_tokens: int | None = None,
) -> BatchPlan | None:
    """Largest micro-batch that fits ``target_vram_gb`` on ``net``, as a
    pinnable ``BatchPlan``.

    ``target_tokens`` (the effective token budget) defaults to
    ``picked_micro_batch * seq_len`` (accum 1, i.e. pure fill). Pass an
    explicit budget to keep a fixed effective-batch and let accum absorb
    the difference. Returns ``None`` if not even ``min_micro_batch`` fits
    (the caller should fall back to a safe small plan).

    On CPU / no CUDA: returns a ``min_micro_batch`` plan (no probing).
    """
    if str(device) == "cpu" or not torch.cuda.is_available():
        mb = max(1, int(min_micro_batch))
        tgt = int(target_tokens) if target_tokens else mb * int(seq_len)
        return BatchPlan.build(
            target_tokens=tgt, micro_batch=mb, seq_len=int(seq_len),
            accum_steps=max(1, -(-tgt // (mb * int(seq_len)))),
        )

    def _probe(mb: int) -> bool:
        try:
            peak = _resident_peak_gb(
                net, micro_batch=mb, seq_len=int(seq_len), device=str(device),
                optimizer_factory=optimizer_factory, loss_step_fn=loss_step_fn,
                new_params=new_params,
            )
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return False
            raise
        return peak <= float(target_vram_gb)

    best = _largest_fitting_micro_batch(
        _probe, low=max(1, int(min_micro_batch)), high=int(micro_batch_high),
    )
    if best is None:
        return None
    tgt = int(target_tokens) if target_tokens else best * int(seq_len)
    accum = max(1, -(-tgt // (best * int(seq_len))))
    return BatchPlan.build(
        target_tokens=tgt, micro_batch=best, seq_len=int(seq_len),
        accum_steps=accum,
    )
