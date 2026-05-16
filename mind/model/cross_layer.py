"""Cross-layer connections for topology mutations.

Every learnable variant is exact identity at fresh init: output == x until its
centered gate moves away from zero. Forward paths avoid per-step CPU sync and
large avoidable activation allocations.
"""
from __future__ import annotations
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

try:
    from mind.signals.candidates import SignalSnapshot, select_multi_skip_depths
except Exception:  # pragma: no cover - import safety during partial package import
    SignalSnapshot = Any  # type: ignore
    select_multi_skip_depths = None  # type: ignore


def _centered_gate(param: torch.Tensor) -> torch.Tensor:
    return 2.0 * torch.sigmoid(param) - 1.0


def _identity_linear(dim: int) -> nn.Linear:
    layer = nn.Linear(dim, dim, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(dim))
    return layer


class NoCrossConnection(nn.Module):
    """Zero-parameter pass-through."""

    def __init__(self) -> None:
        super().__init__()
        self.kuark_kind = "none"

    def forward(self, x: torch.Tensor, prior: Sequence[torch.Tensor]) -> torch.Tensor:
        return x


class SingleSkip(nn.Module):
    """Single projected skip with centered sigmoid gate."""

    def __init__(self, dim: int, skip_depth: int = 2) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if skip_depth < 1:
            raise ValueError(f"skip_depth must be >= 1, got {skip_depth}")
        self.dim = int(dim)
        self.skip_depth = int(skip_depth)
        self.proj = _identity_linear(self.dim)
        self.gate_param = nn.Parameter(torch.zeros(()))
        self.kuark_kind = "single_skip"

    def forward(self, x: torch.Tensor, prior: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(prior) < self.skip_depth:
            return x
        gate = _centered_gate(self.gate_param).to(dtype=x.dtype, device=x.device)
        return x + gate * self.proj(prior[-self.skip_depth])


class MultiSkip(nn.Module):
    """Projected multi-source skip with independent centered gates."""

    def __init__(self, dim: int, depths: tuple[int, ...] = (1, 2, 3)) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if not depths or any(int(d) < 1 for d in depths):
            raise ValueError(f"depths must be non-empty positive ints, got {depths}")
        self.dim = int(dim)
        self.depths = tuple(int(d) for d in depths)
        self.register_buffer("depths_buf", torch.tensor(self.depths, dtype=torch.long), persistent=True)
        self.projs = nn.ModuleList([_identity_linear(self.dim) for _ in self.depths])
        self.gate_params = nn.Parameter(torch.zeros(len(self.depths)))
        self.kuark_kind = "multi_skip"

    def forward(self, x: torch.Tensor, prior: Sequence[torch.Tensor]) -> torch.Tensor:
        out = x
        gates = _centered_gate(self.gate_params).to(dtype=x.dtype, device=x.device)
        for j, depth in enumerate(self.depths):
            if len(prior) >= depth:
                out = out + gates[j] * self.projs[j](prior[-depth])
        return out


class HyperConnection(nn.Module):
    """Causal per-token softmax routing over the last K prior streams."""

    def __init__(self, dim: int, k: int = 3) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if k < 2:
            raise ValueError(f"k must be >= 2, got {k}")
        self.dim = int(dim)
        self.k = int(k)
        self.route_proj = nn.Linear(self.dim, self.k, bias=True)
        with torch.no_grad():
            self.route_proj.weight.zero_()
            self.route_proj.bias.zero_()
        self.gate_param = nn.Parameter(torch.zeros(()))
        self.kuark_kind = "hyper"

    def forward(self, x: torch.Tensor, prior: Sequence[torch.Tensor]) -> torch.Tensor:
        if not prior:
            return x
        take = min(self.k, len(prior))
        gate = _centered_gate(self.gate_param).to(dtype=x.dtype, device=x.device)
        if take == 1:
            return x + gate * prior[-1]
        logits = self.route_proj(x)[..., :take]
        weights = F.softmax(logits, dim=-1).to(dtype=x.dtype)
        mixed = weights[..., 0:1] * prior[-1]
        for j in range(1, take):
            mixed = mixed + weights[..., j:j + 1] * prior[-1 - j]
        return x + gate * mixed


def build_cross_connection(
    kind: str,
    *,
    dim: int | None = None,
    layer_idx: int | None = None,
    signal_snapshot: SignalSnapshot | None = None,
    max_sources: int = 3,
) -> nn.Module:
    """Construct a cross-connection module by axis option name."""
    if kind == "none":
        return NoCrossConnection()
    if dim is None:
        raise ValueError(f"cross_layer_kind={kind!r} requires dim")
    if kind == "single_skip":
        return SingleSkip(dim=dim)
    if kind == "multi_skip":
        depths = (1, 2, 3)
        if layer_idx is not None and select_multi_skip_depths is not None:
            depths = select_multi_skip_depths(
                signal_snapshot,
                int(layer_idx),
                k=max_sources,
                fallback=(1, 2, 3),
            )
        return MultiSkip(dim=dim, depths=depths[:max_sources])
    if kind == "hyper":
        return HyperConnection(dim=dim, k=max(2, int(max_sources)))
    raise ValueError(f"cross_layer_kind={kind!r} not registered")


CROSS_LAYER_OPTIONS: tuple[str, ...] = ("none", "single_skip", "multi_skip", "hyper")


def cross_connection_effective_gain(module: nn.Module, layer_idx: int | None = None) -> float:
    """Return a cheap upper bound for how much a cross-connection can affect x."""
    if hasattr(module, "new"):
        module = module.new
    if isinstance(module, NoCrossConnection):
        return 0.0
    if isinstance(module, SingleSkip):
        if layer_idx is not None and layer_idx < module.skip_depth:
            return 0.0
        return _max_abs_param(_centered_gate(module.gate_param))
    if isinstance(module, MultiSkip):
        gates = _centered_gate(module.gate_params)
        if layer_idx is not None:
            reachable = [j for j, d in enumerate(module.depths) if layer_idx >= d]
            if not reachable:
                return 0.0
            gates = gates[reachable]
        return _max_abs_param(gates)
    if isinstance(module, HyperConnection):
        if layer_idx is not None and layer_idx == 0:
            return 0.0
        return _max_abs_param(_centered_gate(module.gate_param))
    return float("inf")


def simplify_cross_connections(model: nn.Module, gate_threshold: float = 0.0) -> int:
    """Collapse effectively-identity cross-connections back to NoCrossConnection."""
    cross_connections = getattr(model, "cross_connections", None)
    if cross_connections is None:
        return 0
    threshold = max(0.0, float(gate_threshold))
    changed = 0
    device = _first_param_device(model)
    for i, module in enumerate(cross_connections):
        if isinstance(module, NoCrossConnection):
            continue
        if cross_connection_effective_gain(module, layer_idx=i) <= threshold:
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
