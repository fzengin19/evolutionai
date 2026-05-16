"""Probe — run one candidate's mini training pass and measure it.

A probe is `probe_steps` of training plus `probe_eval_count` validation
samples over the bucket dict. The output is a candidate record matching
`docs/specs/SELECTION_ENGINE_SPEC.md §8` — composite scoring lives in
`tournament.py`, this module only measures.

The probe is a clean function: model in, record out. It does *not* roll back
state — the orchestrator owns the snapshot/restore cycle. It also does *not*
inject any mutation; the caller applies the atom-swap before calling.
"""
from __future__ import annotations

import contextlib
import math
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from mind.config import SELECTION, SelectionConfig
from mind.evolution.tournament import probe_time_veto
from mind.model.masked_block import MaskedBlock, msg_ramp_steps
from mind.model.masked_cross import MaskedCross
from mind.training.optimizer import (
    build_optimizer,
    collect_kerple_parameters,
    regularize_kerple_parameters,
)
from mind.training.precision import PrecisionContext
from mind.training.scheduler import apply_lr


def _batch_to_device(arrs: tuple[np.ndarray, np.ndarray], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    inp = torch.from_numpy(arrs[0]).to(device, non_blocking=True)
    tgt = torch.from_numpy(arrs[1]).to(device, non_blocking=True)
    return inp, tgt


def _eval_bucket_loss(
    model,
    bucket_corpora: dict[str, Any],
    batch_size: int,
    val_batches: int,
    device: str,
    seed: int,
    use_amp: bool = True,
) -> dict[str, float]:
    """One float per bucket (mean cross-entropy over `val_batches` random batches)."""
    out: dict[str, float] = {}
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    eval_ctx = (
        torch.amp.autocast(device, dtype=torch.float16)
        if (use_amp and device == "cuda") else contextlib.nullcontext()
    )
    with torch.no_grad():
        with eval_ctx:
            for bucket_name, corpus in bucket_corpora.items():
                losses = []
                for _ in range(val_batches):
                    inp, tgt = _batch_to_device(corpus.random_batch(batch_size, rng), device)
                    logits = model(inp)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)
                    )
                    losses.append(float(loss.item()))
                out[bucket_name] = float(np.mean(losses))
    if was_training:
        model.train()
    return out


def _param_millions(module) -> float:
    if module is None:
        return 0.0
    return sum(p.numel() for p in module.parameters()) / 1e6


def run_probe(
    model,
    train_corpus,
    bucket_corpora: dict[str, Any],
    *,
    probe_steps: int,
    batch_size: int = 16,
    seq_len: int = 128,
    lr: float = 3e-4,
    grad_clip: float = 1.0,
    val_batches: int = 2,
    seed: int = 0,
    no_op_grad_norm_p99: float | None = None,
    cfg: SelectionConfig = SELECTION,
    masked_block: MaskedBlock | MaskedCross | None = None,
    use_amp: bool = True,
    weight_decay: float = 0.01,
) -> dict:
    """Train `probe_steps` and measure. Returns a partial candidate record.

    If `masked_block` is given, its mask ramps 0→1 over
    `cfg.mask_ramp_ratio × probe_steps` (default 0.3). The first ~30% of
    the probe is therefore base-dominated; the remaining ~70% is the new
    gene at mask=1, which is where it actually trains and gets measured.

    Probe-time veto is checked every step; on hit, the probe aborts cleanly
    and returns a record with `veto_reason` set.
    """
    device = next(model.parameters()).device.type
    rng = np.random.default_rng(seed)

    # Measure both the temporary probe branch cost and the true post-commit
    # model-size delta. Legacy `param_delta_M` keeps the old probe-branch
    # meaning for existing logs; scoring uses `net_param_delta_M`.
    if masked_block is not None:
        probe_param_delta_M = _param_millions(masked_block.new)
        net_param_delta_M = probe_param_delta_M - _param_millions(masked_block.base)
    else:
        probe_param_delta_M = 0.0
        net_param_delta_M = 0.0

    # CRITICAL: build a fresh optimizer from `model.parameters()` AFTER the
    # caller has applied any atom_swap. If we reused an outer optimizer, the
    # newly-added MaskedBlock.new params wouldn't be in any param_group and
    # `step()` would silently skip them — the new gene would never learn.
    # Per-probe AdamW also gives every candidate the same zero-momentum start.
    probe_optim = build_optimizer(
        model,
        lr=lr,
        weight_decay=weight_decay,
    )
    kerple_params = collect_kerple_parameters(model)
    apply_lr(probe_optim, lr)

    eval_count = cfg.probe_eval_count
    eval_every = max(1, probe_steps // eval_count)
    eval_steps_set = {min(probe_steps - 1, (i + 1) * eval_every - 1) for i in range(eval_count)}

    ramp_steps = msg_ramp_steps(probe_steps, cfg.mask_ramp_ratio) if masked_block is not None else 0
    if masked_block is not None:
        masked_block.set_mask(0.0)

    grad_norm_history: list[float] = []
    loss_eval_pts: list[float] = []
    veto_reason: str | None = None
    veto_step: int | None = None
    t0 = time.time()
    model.train()
    clamp_interval = max(1, int(cfg.kerple_clamp_interval_steps))
    # AMP path needs a CUDA device + dtype that supports it. On CPU (mostly
    # tests) we run plain fp32 so the same probe code works everywhere.
    amp_active = use_amp and device == "cuda"
    precision = PrecisionContext(device=device, dtype="fp16") if amp_active else None

    for step in range(probe_steps):
        try:
            inp, tgt = _batch_to_device(train_corpus.random_batch(batch_size, rng), device)
            probe_optim.zero_grad(set_to_none=True)
            if precision is not None:
                ctx = precision.autocast()
                use_scaler = precision.scaler
            else:
                ctx = contextlib.nullcontext()
                use_scaler = None
            with ctx:
                logits = model(inp)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)
                )

            if use_scaler is not None:
                use_scaler.scale(loss).backward()
                use_scaler.unscale_(probe_optim)
            else:
                loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            grad_norm_v = float(grad_norm.item())
            grad_norm_history.append(grad_norm_v)

            if use_scaler is not None:
                use_scaler.step(probe_optim)
                use_scaler.update()
            else:
                probe_optim.step()

            # Plan §14A.2 + Remediation §3.A2: scale collapse → hard veto.
            # 13+ halvings (scale < 8) means gradients have been silently
            # zeroed for a while; further training is noise. Surface it as
            # a vetoable signal so the selection engine never crowns this
            # candidate.
            if precision is not None and precision.detect_scale_collapse():
                veto_reason = "gradient_underflow_collapse"
                veto_step = step
                break

            if (step + 1) % clamp_interval == 0 or step == probe_steps - 1:
                regularize_kerple_parameters(
                    kerple_params,
                    lr=lr,
                    weight_decay=cfg.kerple_weight_decay,
                    interval_steps=clamp_interval,
                    min_value=cfg.kerple_log_min,
                    max_value=cfg.kerple_log_max,
                )

            loss_v = float(loss.item())

            veto_reason = probe_time_veto(
                step_loss=loss_v if math.isnan(loss_v) or math.isinf(loss_v) else None,
                step_grad=grad_norm_v if math.isnan(grad_norm_v) or math.isinf(grad_norm_v) else None,
                cfg=cfg,
            )
            if veto_reason is None and no_op_grad_norm_p99 is not None and len(grad_norm_history) >= 3:
                p99 = float(np.percentile(grad_norm_history, 99))
                veto_reason = probe_time_veto(
                    grad_norm_p99=p99,
                    no_op_grad_norm_p99=no_op_grad_norm_p99,
                    cfg=cfg,
                )
            if veto_reason is not None:
                break

            if masked_block is not None and step < ramp_steps:
                masked_block.step_mask(ramp_steps)

            if step in eval_steps_set:
                bucket_losses_now = _eval_bucket_loss(
                    model, bucket_corpora,
                    batch_size=max(1, batch_size // 2),
                    val_batches=val_batches,
                    device=device,
                    seed=seed + 7919 + step,
                )
                loss_eval_pts.append(float(np.mean(list(bucket_losses_now.values()))))

        except torch.cuda.OutOfMemoryError:    # pragma: no cover — hard to test
            veto_reason = "oom"
            torch.cuda.empty_cache()
            break

    wall = time.time() - t0

    # Final bucket eval — even on veto we report whatever buckets we can.
    bucket_losses: dict[str, float] = {}
    if veto_reason is None:
        bucket_losses = _eval_bucket_loss(
            model, bucket_corpora,
            batch_size=max(1, batch_size // 2),
            val_batches=val_batches,
            device=device,
            seed=seed + 31337,
            use_amp=amp_active,
        )

    # `during_ramp` lets the replay tool count "scale collapsed mid-mask-ramp"
    # separately from "collapsed post-ramp" — the former often means false
    # positive (ramp itself dipped the scale), the latter is a real signal.
    during_ramp = (
        veto_reason == "gradient_underflow_collapse"
        and masked_block is not None
        and veto_step is not None
        and veto_step < ramp_steps
    )
    return {
        "veto_reason": veto_reason,
        "bucket_val_loss": bucket_losses,
        "loss_eval_pts": loss_eval_pts,
        "grad_norm_history": grad_norm_history,
        "param_delta_M": float(probe_param_delta_M),
        "probe_param_delta_M": float(probe_param_delta_M),
        "net_param_delta_M": float(net_param_delta_M),
        "probe_wall_clock_sec": wall,
        "during_ramp": during_ramp,
    }
