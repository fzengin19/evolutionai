"""Cross-layer connections — Faz 11 (master plan §11).

Each MindModel layer has a *cross-connection* slot that runs **before** the
block's own forward. By default it's `NoCrossConnection` (identity passthrough,
zero params). Mutations on the `cross_layer` axis (`topology:` namespace,
Faz 11) swap this slot for one of:

  - SingleSkip:  out = x + α * prior[i-k]    (k=2 default)
  - MultiSkip:   out = x + sum_j α_j * prior[i-1-j]    (j∈[0..K-1])
  - HyperConnection: K input rates × M routing weights — minimal-shape
    realisation of `Hyper-Connections` paper. Same α=0 gate trick.

**MSG byte-exact contract**: every variant initialises its gate(s) to **zero**
so a freshly inserted cross-connection produces output == x byte-exact. The
optimizer then learns the gates over the post-mask probe steps. Without this,
the function-preserving promise of MSG breaks for topology mutations.

Forward signature is `forward(x, prior)` where `prior` is a `list[Tensor]`
of every preceding block's output. `prior` may be empty (first layer): all
variants must handle that gracefully by returning `x` unchanged.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


# ---------- variants ----------


class NoCrossConnection(nn.Module):
    """Zero-parameter pass-through. The V0 default for every layer."""

    def __init__(self) -> None:
        super().__init__()
        self.kuark_kind = "none"

    def forward(self, x: torch.Tensor, prior: Sequence[torch.Tensor]) -> torch.Tensor:
        return x


class SingleSkip(nn.Module):
    """`out = x + α * prior[-k]` with α a learnable scalar, α(init)=0.

    `skip_depth` is how many layers back we reach (1 = previous layer,
    2 = two layers back, etc). When `prior` doesn't yet have `skip_depth`
    entries (early layers), this collapses to identity.
    """

    def __init__(self, skip_depth: int = 2) -> None:
        super().__init__()
        if skip_depth < 1:
            raise ValueError(f"skip_depth must be >= 1, got {skip_depth}")
        self.skip_depth = skip_depth
        self.alpha = nn.Parameter(torch.zeros(()))
        self.kuark_kind = "single_skip"

    def forward(self, x: torch.Tensor, prior: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(prior) < self.skip_depth:
            return x
        skip = prior[-self.skip_depth]
        return x + self.alpha * skip


class MultiSkip(nn.Module):
    """`out = x + sum_j α_j * prior[-1-j]` for j in [0..K-1], all α_j init 0.

    Default K=3 reaches up to 3 layers back. Layers with shorter `prior` use
    only the available skips; the rest of the gates are unused that step.
    """

    def __init__(self, depths: tuple[int, ...] = (1, 2, 3)) -> None:
        super().__init__()
        if not depths or any(d < 1 for d in depths):
            raise ValueError(f"depths must be non-empty positive ints, got {depths}")
        self.depths = tuple(depths)
        self.alphas = nn.Parameter(torch.zeros(len(depths)))
        self.kuark_kind = "multi_skip"

    def forward(self, x: torch.Tensor, prior: Sequence[torch.Tensor]) -> torch.Tensor:
        out = x
        for j, d in enumerate(self.depths):
            if len(prior) >= d:
                out = out + self.alphas[j] * prior[-d]
        return out


class HyperConnection(nn.Module):
    """Minimal hyper-connection: learnable mixing matrix over the last K prior
    layers (K=3 default). Routes the last K outputs into a single combined
    skip via a `K`-vector of gates plus a `dim`-aligned scalar gate.

    Mask=0-init: both `weights` and `out_gate` start at zero so the full
    expression `out = x + out_gate * (sum_k weights[k] * prior[-1-k])` is
    exactly `x` at fresh init. The first gradient step breaks the symmetry.
    """

    def __init__(self, k: int = 3) -> None:
        super().__init__()
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = k
        self.weights = nn.Parameter(torch.zeros(k))
        self.out_gate = nn.Parameter(torch.zeros(()))
        self.kuark_kind = "hyper"

    def forward(self, x: torch.Tensor, prior: Sequence[torch.Tensor]) -> torch.Tensor:
        if not prior:
            return x
        take = min(self.k, len(prior))
        # prior[-1] is the most recent; prior[-take] is the oldest within reach.
        contrib = torch.zeros_like(x)
        for j in range(take):
            contrib = contrib + self.weights[j] * prior[-1 - j]
        return x + self.out_gate * contrib


# ---------- registry ----------


def build_cross_connection(kind: str) -> nn.Module:
    """Construct a cross-connection module by axis option name."""
    if kind == "none":
        return NoCrossConnection()
    if kind == "single_skip":
        return SingleSkip()
    if kind == "multi_skip":
        return MultiSkip()
    if kind == "hyper":
        return HyperConnection()
    raise ValueError(f"cross_layer_kind={kind!r} not registered")


CROSS_LAYER_OPTIONS: tuple[str, ...] = ("none", "single_skip", "multi_skip", "hyper")
