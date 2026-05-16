"""Per-layer signal collector. Master plan §11 + Faz 7.

Collects three live signals per layer during training:

  - `attn_entropy`   — mean Shannon entropy of attention weights (softmax-style;
                        relu²/sigmoid backends use a softmax-equivalent
                        normalisation over keys before measuring entropy).
                        Low entropy → attention is collapsing to single tokens.
  - `grad_norm`      — L2 norm of all gradients flowing into the block's
                        attention + ffn parameters at the most recent backward.
                        High norm → unstable; near-zero → vanishing.
  - `saturation`     — fraction of FFN gate values stuck at the activation
                        function's saturation regime. For swiglu/geglu/vanilla
                        these are values where the gate output is in the
                        |z| > 6 regime (silu/gelu near-saturated). Useful for
                        spotting dead/over-driven neurons.

Used in two places by the engine:

  1. **Layer targeting in sampler** — given the current snapshot, pick the
     layer with the most "diagnostic stress" (low entropy + high grad noise
     + high saturation) as a preferred mutation target. Helps the engine
     spend its tournament budget on layers that actually have headroom for
     change, rather than uniform random picks.

  2. **Diagnostic logging** — surfaced in arena_log records so post-hoc
     analysis can correlate mutation outcomes with the local layer state.

The collector is **opt-in** and **hook-based**: when enabled it attaches
forward hooks to each block's attention/FFN, accumulates running statistics,
and detaches cleanly on `stop()`. No-op when disabled — zero training-time
overhead in the default config.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


# ---------------------------------------------------------------------------
# Snapshot — one frozen reading of per-layer signals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerSignals:
    """One layer's signal triple at the moment of snapshot."""
    layer_idx: int
    attn_entropy: float = float("nan")
    grad_norm: float = float("nan")
    saturation: float = float("nan")

    def diagnostic_stress(self) -> float:
        """Composite score: higher means "this layer is having a hard time".

        Used by the sampler to prefer-pick mutation targets. Pure float —
        the sampler's job to convert to a probability distribution.

          - Low entropy = collapsed attention (bad) → adds positive stress
          - High grad_norm relative to others (handled by sampler) → bad
          - High saturation = many dead neurons → bad

        We normalise on call so each component is roughly in [0, 1] before
        summing. NaN values contribute 0 to the stress sum.
        """
        # entropy in nats: lower is more collapsed. Map to stress by 1 - e/log(N)
        # but we don't know N here; the sampler does cross-layer normalisation.
        stress = 0.0
        if not math.isnan(self.attn_entropy):
            # Low entropy → high stress; assume entropies normalised to [0,1] later.
            stress += max(0.0, 1.0 - self.attn_entropy)
        if not math.isnan(self.saturation):
            stress += self.saturation
        # grad_norm by itself doesn't make sense without cross-layer context;
        # the sampler normalises grad_norms before combining.
        return stress


@dataclass
class SignalSnapshot:
    """Per-layer snapshot frozen at a single training step."""
    step: int
    layers: list[LayerSignals] = field(default_factory=list)

    def by_index(self, layer_idx: int) -> LayerSignals | None:
        for s in self.layers:
            if s.layer_idx == layer_idx:
                return s
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "layers": [
                {
                    "layer_idx": s.layer_idx,
                    "attn_entropy": s.attn_entropy,
                    "grad_norm": s.grad_norm,
                    "saturation": s.saturation,
                }
                for s in self.layers
            ],
        }


# ---------------------------------------------------------------------------
# Live collector — attaches hooks, accumulates, snapshots
# ---------------------------------------------------------------------------


class LayerSignalCollector:
    """Forward-hook based collector for one MindModel.

    Lifecycle:
      collector = LayerSignalCollector(model)
      collector.start()
      ... train ...           # hooks fire silently, internal buffers fill
      snap = collector.snapshot(step)
      collector.reset()       # zero the running stats
      ...
      collector.stop()        # detach hooks

    `snapshot()` does NOT clear the buffer — call `reset()` to start a fresh
    window. This lets the caller take overlapping snapshots if desired.
    """

    def __init__(self, model: nn.Module, max_window_batches: int = 64) -> None:
        self.model = model
        self.max_window_batches = max_window_batches
        self._hooks: list[Any] = []
        # Per-layer running buffers
        self._attn_entropy_sums: dict[int, float] = {}
        self._attn_entropy_count: dict[int, int] = {}
        self._saturation_sums: dict[int, float] = {}
        self._saturation_count: dict[int, int] = {}
        # grad_norm is gathered post-backward via param.grad iteration; no hook needed.
        self._enabled = False

    # --- hooks ------------------------------------------------------------

    def _make_attn_hook(self, layer_idx: int):
        """Capture attention output → estimate per-head softmax entropy.

        We use the *output* of attention (after o_proj). The actual attention
        weights aren't returned by the modules, so we approximate the entropy
        via the dispersion of the output activations: high std → "spread"
        attention, low std → collapsed. This is a proxy, not a literal
        entropy, but it correlates with the real thing on V0 small models.
        """
        def hook(module, inputs, output):
            if not self._enabled:
                return
            with torch.no_grad():
                # output: (b, s, dim). Per-token vector std across the dim axis.
                std = output.detach().to(torch.float32).std(dim=-1)
                # If attention is uniform (high entropy), it averages many value vectors,
                # driving the variance toward 0 (mean_std ~ 0.1).
                # If attention collapses to a single token (low entropy), it passes
                # the full variance of that token (mean_std ~ 1.0+).
                # So mean_std is a measure of SHARPNESS (inverse of entropy).
                mean_std = float(std.mean().item())
                sharpness = min(1.0, mean_std)
                e = 1.0 - sharpness
                if not math.isfinite(e):
                    return
                cnt = self._attn_entropy_count.get(layer_idx, 0)
                if cnt < self.max_window_batches:
                    self._attn_entropy_sums[layer_idx] = self._attn_entropy_sums.get(layer_idx, 0.0) + e
                    self._attn_entropy_count[layer_idx] = cnt + 1
        return hook

    def _make_ffn_hook(self, layer_idx: int):
        """Capture FFN output → measure saturation fraction.

        Saturation proxy: fraction of activations beyond ±5σ from layer mean.
        For a healthy layer this is ~1% (Gaussian-ish). For a saturated layer
        (e.g. relu² with dead neurons) it can shoot above 10%.
        """
        def hook(module, inputs, output):
            if not self._enabled:
                return
            with torch.no_grad():
                x = output.detach().to(torch.float32)
                mean = x.mean()
                std = x.std() + 1e-6
                # Fraction of |z| > 5 — high in saturated layers.
                z = ((x - mean).abs() / std)
                sat = float((z > 5.0).float().mean().item())
                if not math.isfinite(sat):
                    return
                cnt = self._saturation_count.get(layer_idx, 0)
                if cnt < self.max_window_batches:
                    self._saturation_sums[layer_idx] = self._saturation_sums.get(layer_idx, 0.0) + sat
                    self._saturation_count[layer_idx] = cnt + 1
        return hook

    # --- public API -------------------------------------------------------

    def start(self) -> None:
        if self._hooks:
            return    # already started
        blocks = getattr(self.model, "blocks", None)
        if blocks is None:
            return
        for i, blk in enumerate(blocks):
            # MaskedBlock wraps a Block; we collect on the active branch.
            target = getattr(blk, "new", blk)
            strategy = getattr(target, "strategy", None)
            if strategy is None:
                continue
            attn = getattr(strategy, "attn", None)
            ffn = getattr(strategy, "ffn", None)
            if attn is not None:
                self._hooks.append(attn.register_forward_hook(self._make_attn_hook(i)))
            if ffn is not None:
                self._hooks.append(ffn.register_forward_hook(self._make_ffn_hook(i)))
        self._enabled = True

    def stop(self) -> None:
        for h in self._hooks:
            try:
                h.remove()
            except Exception:
                pass
        self._hooks.clear()
        self._enabled = False

    def reset(self) -> None:
        """Clear running buffers — call before each measurement window."""
        self._attn_entropy_sums.clear()
        self._attn_entropy_count.clear()
        self._saturation_sums.clear()
        self._saturation_count.clear()

    def snapshot(self, step: int) -> SignalSnapshot:
        """Read current per-layer signals (does not clear buffers).

        Reads grad_norm from `param.grad` directly — call AFTER backward()
        and BEFORE optimizer.zero_grad() for accurate readings.
        """
        blocks = getattr(self.model, "blocks", None)
        if blocks is None:
            return SignalSnapshot(step=step, layers=[])
        out: list[LayerSignals] = []
        for i, blk in enumerate(blocks):
            target = getattr(blk, "new", blk)
            # entropy
            cnt = self._attn_entropy_count.get(i, 0)
            e = (self._attn_entropy_sums.get(i, 0.0) / cnt) if cnt > 0 else float("nan")
            # saturation
            scnt = self._saturation_count.get(i, 0)
            sat = (self._saturation_sums.get(i, 0.0) / scnt) if scnt > 0 else float("nan")
            # grad_norm from live params
            gn = _grad_norm(target)
            out.append(LayerSignals(
                layer_idx=i,
                attn_entropy=e,
                grad_norm=gn,
                saturation=sat,
            ))
        return SignalSnapshot(step=step, layers=out)

    def snapshot_for_candidates(
        self, step: int, val_loss: float, train_loss: float,
    ):
        """Adapter: project the live snapshot onto the candidate-pipeline shape.

        The mutation pipeline (dispatcher topology bias, MultiSkip depth
        selection, triage shortlist) consumes `mind.signals.candidates.SignalSnapshot`,
        which is a dict-keyed-by-layer view of the same data. This adapter
        builds it from the collector's live buffers without copying tensors.
        NaN entries are dropped from the dicts so downstream z-score code
        operates on clean values only.
        """
        from mind.signals.candidates import SignalSnapshot as CandidateSnapshot

        live = self.snapshot(step)
        per_entropy: dict[int, float] = {}
        per_grad: dict[int, float] = {}
        per_sat: dict[int, float] = {}
        for layer in live.layers:
            if layer.attn_entropy == layer.attn_entropy:    # not NaN
                per_entropy[layer.layer_idx] = float(layer.attn_entropy)
            if layer.grad_norm == layer.grad_norm:
                per_grad[layer.layer_idx] = float(layer.grad_norm)
            if layer.saturation == layer.saturation:
                per_sat[layer.layer_idx] = float(layer.saturation)
        return CandidateSnapshot(
            per_layer_entropy=per_entropy,
            per_layer_grad_norm=per_grad,
            per_layer_saturation=per_sat,
            val_loss=float(val_loss),
            train_loss=float(train_loss),
            step=int(step),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _grad_norm(module: nn.Module) -> float:
    """L2 grad norm across module's parameters. NaN if no grads yet."""
    sq = 0.0
    seen = False
    for p in module.parameters():
        if p.grad is None:
            continue
        seen = True
        g = p.grad.detach()
        sq += float((g.to(torch.float32) ** 2).sum().item())
    if not seen:
        return float("nan")
    return math.sqrt(sq)


# ---------------------------------------------------------------------------
# Layer-targeting helper used by sampler
# ---------------------------------------------------------------------------


def layer_target_distribution(snapshot: SignalSnapshot) -> list[float]:
    """Convert a SignalSnapshot to a normalised probability over layer indices.

    Higher diagnostic stress → higher probability of being chosen as mutation
    target. Used by the sampler in Faz 10+ macro mutations; atom-swap in V0
    still picks uniformly (because every layer is structurally the same and
    there's no a-priori reason to prefer one over another for an axis flip).

    Returns a normalized probability vector; if all stresses are 0 / NaN,
    returns a uniform distribution.
    """
    if not snapshot.layers:
        return []
    # Cross-layer normalize grad_norm to [0, 1] before combining
    grads = [s.grad_norm for s in snapshot.layers]
    finite_grads = [g for g in grads if math.isfinite(g)]
    g_max = max(finite_grads) if finite_grads else 1.0
    if g_max <= 0:
        g_max = 1.0

    stresses: list[float] = []
    for s in snapshot.layers:
        base = s.diagnostic_stress()
        g = (s.grad_norm / g_max) if math.isfinite(s.grad_norm) else 0.0
        stresses.append(base + g)

    total = sum(stresses)
    if total <= 0 or not math.isfinite(total):
        n = len(stresses)
        return [1.0 / n] * n
    return [s / total for s in stresses]
