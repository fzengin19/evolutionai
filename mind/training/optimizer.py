"""AdamW factory with sensible param groups.

Weight decay = 0.01 on 2D+ weights (linears, embeddings); 0.0 on biases and
norm parameters. Standard practice for transformer training.
"""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


def build_optimizer(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    kerple_weight_decay: float | None = None,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    # `kerple_weight_decay` is accepted for backwards compatibility, but it is
    # intentionally not implemented as a separate AdamW param group. On ROCm +
    # display GPUs, that tiny extra group adds per-step optimizer kernels and
    # can make the compositor stutter. Kerple regularization is applied
    # periodically by `regularize_kerple_parameters` instead.
    decay_params, nodecay_params = _split_params(model.parameters())
    groups = [
        {"params": decay_params, "weight_decay": weight_decay, "lr": lr},
        {"params": nodecay_params, "weight_decay": 0.0, "lr": lr},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)


def _split_params(params: Iterable[nn.Parameter]) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """1D params (biases, norm γ) get no weight decay; everything else does."""
    decay, nodecay = [], []
    for p in params:
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else nodecay).append(p)
    return decay, nodecay


def _split_named_params(
    params: Iterable[tuple[str, nn.Parameter]],
) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Split params with Kerple log_p/log_r in their own decay group."""
    decay, nodecay, kerple = [], [], []
    for name, p in params:
        if not p.requires_grad:
            continue
        if _is_kerple_log_param(name):
            kerple.append(p)
        else:
            (decay if p.dim() >= 2 else nodecay).append(p)
    return decay, nodecay, kerple


def _is_kerple_log_param(name: str) -> bool:
    return (
        name.endswith(".pos.log_p")
        or name.endswith(".pos.log_r")
        or ".pos.log_p" in name
        or ".pos.log_r" in name
    )


def collect_kerple_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return Kerple log parameters once so the train loop needn't rescan names."""
    return [
        p for name, p in model.named_parameters()
        if p.requires_grad and _is_kerple_log_param(name)
    ]


@torch.no_grad()
def clamp_kerple_parameters(
    model_or_params: nn.Module | Iterable[nn.Parameter],
    min_value: float = -2.0,
    max_value: float = 2.0,
) -> None:
    """Clamp Kerple log parameters to prevent attention-bias saturation."""
    params = (
        collect_kerple_parameters(model_or_params)
        if isinstance(model_or_params, nn.Module)
        else model_or_params
    )
    for p in params:
        p.clamp_(min_value, max_value)


@torch.no_grad()
def regularize_kerple_parameters(
    params: Iterable[nn.Parameter],
    *,
    lr: float,
    weight_decay: float,
    interval_steps: int,
    min_value: float = -2.0,
    max_value: float = 2.0,
) -> None:
    """Periodic Kerple log decay + clamp without adding per-step optimizer kernels."""
    params = list(params)
    if not params:
        return
    if weight_decay > 0.0 and lr > 0.0 and interval_steps > 0:
        factor = max(0.0, 1.0 - float(lr) * float(weight_decay) * float(interval_steps))
        for p in params:
            p.mul_(factor)
    clamp_kerple_parameters(params, min_value, max_value)


def count_optimizer_params(opt: torch.optim.Optimizer) -> dict[str, int]:
    """Return {group_name: param_count}; useful for sanity checks."""
    out = {}
    for i, g in enumerate(opt.param_groups):
        out[f"group_{i}_wd={g['weight_decay']}"] = sum(
            p.numel() for p in g["params"] if p.requires_grad
        )
    return out
