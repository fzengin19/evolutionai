"""Private helpers shared between FrozenWarmupIntegration and AsymmetricOptimIntegration.

Both strategies need to:
1. Extract the freshly-inserted parameters from a ``MutationHandle``
   (so they can freeze / unfreeze / register with the optimizer).
2. Detect a plateau in a rolling loss history (for early-exit
   on "catch-up didn't help anymore").
3. Register the freshly-inserted parameters with the live optimizer
   so ``optimizer.step()`` actually updates them (plan section A.7 B2:
   the dock must hand the new params to the live optimizer).

Centralising them in one place avoids two copies drifting out of
sync. ``MaskRampIntegration`` doesn't use either helper (it works
at the ``set_mask`` level, not at the parameter level) so it is
NOT included here.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch.nn import Parameter

from evolutionai.core.types.descriptors import MutationHandle


def extract_new_params(handle: MutationHandle) -> list[Parameter]:
    """Collect parameter-like instances from the mutation handle's wrapped module.

    Iterates the wrapped module's ``parameters()`` method and returns
    items that look like parameters (have ``data`` and ``requires_grad_``).
    The return type is tightened to ``list[Parameter]`` for callers
    that rely on the parameter-level API. Non-parameter objects (e.g.
    dataclass test doubles) are filtered out; objects that lack
    ``parameters()`` are tolerated as an empty iterator.
    """
    params: list[Parameter] = []
    wrapped = handle.wrapped
    iterator: Iterable[object] = getattr(wrapped, "parameters", lambda: ())()
    for p in iterator:
        if hasattr(p, "requires_grad_") and hasattr(p, "data"):
            params.append(p)  # type: ignore[arg-type]
    return params


def register_new_params(
    optimizer: object, new_params: list[Parameter], *, lr: float
) -> None:
    """Add the freshly-inserted ``nn.Parameter`` instances to the live optimizer.

    Plan section A.7 B2 -- pre-fix the three integration strategies
    either (a) skipped this step entirely (``mask_ramp``, ``frozen_warmup``)
    or (b) registered the ``.data`` Tensor view instead of the Parameter
    (``asymmetric_optim``), so ``optimizer.step()`` never updated the
    freshly-inserted block. This helper centralises the canonical idiom:

        optimizer.add_param_group({"params": list(new_params), "lr": lr})

    Only real ``torch.nn.Parameter`` instances are forwarded (test
    doubles are filtered out so unit tests that pass ``_Param``
    dataclass objects don't blow up ``add_param_group``'s validation).

    Silently no-ops when ``optimizer`` is not a real ``torch.optim.Optimizer``
    or when no real nn.Parameter remains.
    """
    if not isinstance(optimizer, torch.optim.Optimizer):
        return
    real_params = [p for p in new_params if isinstance(p, Parameter)]
    if not real_params:
        return
    # Preserve the SF-NorMuon 2D/1D grouping contract: matrices (ndim >= 2) inherit
    # the optimizer default weight_decay; 1-D params (norms/gains/biases) go into
    # their OWN group with weight_decay=0.0. Otherwise a fresh block's 1-D params
    # inherit the optimizer default decay (0.05 for SF-NorMuon) and get pulled toward
    # zero -- the exact rule the initial _sf_param_groups split enforces. Splitting is
    # optimizer-agnostic (wd=0.0 on 1-D is the right default for AdamW-style decay too).
    hidden_2d = [p for p in real_params if p.ndim >= 2]
    one_d = [p for p in real_params if p.ndim < 2]
    if hidden_2d:
        optimizer.add_param_group({"params": list(hidden_2d), "lr": float(lr)})
    if one_d:
        optimizer.add_param_group(
            {"params": list(one_d), "lr": float(lr), "weight_decay": 0.0})


def is_plateau(history: list[float], *, window: int, min_improvement: float) -> bool:
    """True if the loss span over the last ``window`` samples is below ``min_improvement``.

    "Span" = ``max - min`` over the window. A small span means the
    loss curve has stopped making meaningful progress at this scale.
    The window samples are caller-supplied (typically the catch-up
    phase only, but anything is fine -- the check is purely numerical).
    """
    if len(history) < window:
        return False
    windowed = history[-window:]
    span = max(windowed) - min(windowed)
    return span < min_improvement