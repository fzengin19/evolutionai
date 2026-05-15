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
        # Build from the first reachable prior instead of zeros_like(x) so a
        # committed hyper link does not allocate a full activation-sized buffer
        # every forward pass.
        contrib = self.weights[0] * prior[-1]
        for j in range(1, take):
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


def cross_connection_effective_gain(module: nn.Module, layer_idx: int | None = None) -> float:
    """Return a cheap upper bound for how much a cross-connection can affect x.

    This is used only at safe structural boundaries (checkpoint load / mutation
    absorb), never inside the hot forward path. Topology mutations are almost
    parameter-free but can be compute-expensive; if their learned gates are still
    effectively zero, keeping the module in runtime is all cost and no signal.
    """
    if hasattr(module, "new"):
        module = module.new  # MaskedCross-like wrapper
    if isinstance(module, NoCrossConnection):
        return 0.0
    if isinstance(module, SingleSkip):
        if layer_idx is not None and layer_idx < module.skip_depth:
            return 0.0
        return _max_abs_param(module.alpha)
    if isinstance(module, MultiSkip):
        alphas = module.alphas
        if layer_idx is not None:
            reachable = [j for j, d in enumerate(module.depths) if layer_idx >= d]
            if not reachable:
                return 0.0
            alphas = alphas[reachable]
        return _max_abs_param(alphas)
    if isinstance(module, HyperConnection):
        if layer_idx is not None and layer_idx == 0:
            return 0.0
        return _max_abs_param(module.out_gate) * float(module.weights.detach().abs().sum().item())
    return float("inf")


def simplify_cross_connections(model: nn.Module, gate_threshold: float = 0.0) -> int:
    """Collapse effectively-identity cross-connections back to NoCrossConnection.

    The simplification is intentionally structural and sparse: it runs after
    checkpoint load and after topology commit. It does not run in every forward,
    so probe-time topology gates can still learn from zero without losing
    gradients.
    """
    cross_connections = getattr(model, "cross_connections", None)
    if cross_connections is None:
        return 0
    threshold = max(0.0, float(gate_threshold))
    changed = 0
    device = _first_param_device(model)
    for i, module in enumerate(cross_connections):
        if isinstance(module, NoCrossConnection):
            continue
        gain = cross_connection_effective_gain(module, layer_idx=i)
        if gain <= threshold:
            replacement = NoCrossConnection()
            if device is not None:
                replacement = replacement.to(device)
            cross_connections[i] = replacement
            changed += 1
    return changed


def _max_abs_param(t: torch.Tensor) -> float:
    return float(t.detach().abs().max().item())


def _first_param_device(module: nn.Module):
    for p in module.parameters():
        return p.device
    return None
