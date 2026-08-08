"""Zero-shock adaptive BP refinement adapter for the saturated base network.

Wraps ONLY plain-softmax attention layers of a loaded MindNetwork with
content-gated multi-hop refinement (the mechanism validated in
experiments/attention_refinement/2026-07-09-bp-one-step/):

    base  = SDPA(q, k, v)                      (untouched fast path)
    W     = softmax(q k^T * scale + causal)    (explicit weights, hops only)
    ref_t = W^{t+1} v                          (t = 1..max_hops)
    gate  = tanh(hop_gate(x))                  (per token/head/hop, ZERO-init)
    out   = out_proj(base + sum_t gate_t * ref_t)

Function preservation: hop_gate weight AND bias are zero-initialized, so at
step 0 the wrapped layer's output is BIT-IDENTICAL to the original layer
(gates are exactly 0; the added term vanishes). Causality: W is built with an
additive -inf upper-triangular mask, so softmax puts EXACT zeros above the
diagonal and every power W^t stays lower-triangular (unit-tested).

Optimizer-safety design: the adapter SHARES the original submodules
(``qkv``, ``out``, ``q_norm``, ``k_norm`` are the SAME tensor objects as the
loaded layer's). Consequences, all load-bearing:
  - an optimizer built on the vanilla net BEFORE adaptation keeps valid
    references (its restored sf_normuon state stays attached);
  - the state_dict keys of every pre-existing weight are unchanged;
  - byte-equality of old weights after adaptation is trivially exact.
Only the new ``hop_gate`` Linear adds parameters (dim x n_heads*max_hops + bias).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from evolutionai.model.axes.attention.softmax import SoftmaxAttention

MAX_HOPS = 4


class HopSoftmaxAttention(SoftmaxAttention):
    """SoftmaxAttention + content-gated multi-hop refinement (zero-shock)."""

    def __init__(self, dim: int, n_heads: int, head_dim: int, *, qk_norm: bool,
                 norm_eps: float = 1e-6, max_hops: int = MAX_HOPS) -> None:
        super().__init__(dim, n_heads, head_dim, qk_norm=qk_norm, norm_eps=norm_eps)
        self.max_hops = int(max_hops)
        self.hop_gate = nn.Linear(dim, n_heads * self.max_hops)
        self.reset_hop_gate()
        # Diagnostics (refreshed only under no_grad evals -- cheap train steps).
        self.last_gate_mean = 0.0
        self.last_gate_std = 0.0
        self.last_hop_usage = [0.0] * self.max_hops
        self.last_refine_ratio = 0.0
        self.last_window_gate = None  # [B] mean |gate| per sequence (correlation)

    def reset_hop_gate(self) -> None:
        nn.init.zeros_(self.hop_gate.weight)
        nn.init.zeros_(self.hop_gate.bias)

    @classmethod
    def from_softmax(cls, src: SoftmaxAttention, *, max_hops: int = MAX_HOPS
                     ) -> "HopSoftmaxAttention":
        """Build a wrapper that SHARES src's parameter tensors (no copies)."""
        wrapped = cls(src.dim, src.n_heads, src.head_dim, qk_norm=src.qk_norm,
                      norm_eps=src.norm_eps, max_hops=max_hops)
        wrapped.qkv = src.qkv        # shared nn.Linear instances / Parameters
        wrapped.out = src.out
        if src.qk_norm:
            wrapped.q_norm = src.q_norm
            wrapped.k_norm = src.k_norm
        return wrapped

    @property
    def is_fast_path(self) -> bool:  # the hop branch is not fused
        return False

    def _run_forward_3d(self, x: Tensor, position: object) -> Tensor:
        q, k, v = self._split_heads(self.qkv(x))
        q, k = self._maybe_apply_position(q, k, position)
        q, k = self._maybe_qk_norm(q, k)
        base = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)

        b, h, s, _ = q.shape
        t_hops = self.max_hops
        gate = torch.tanh(self.hop_gate(x)).view(b, s, h, t_hops).permute(0, 2, 1, 3)
        # Explicit weights for the hop terms only. Additive -inf mask -> exact
        # zeros above the diagonal -> every W^t is strictly causal.
        mask = torch.triu(
            torch.full((s, s), float("-inf"), device=x.device, dtype=q.dtype),
            diagonal=1)
        weights = torch.softmax(
            torch.matmul(q, k.transpose(-2, -1)) * self.scale + mask, dim=-1)
        ref = torch.matmul(weights, v)             # 1-hop read (manual path)
        out = base
        for t in range(t_hops):
            ref = torch.matmul(weights, ref)       # (t+2)-hop read
            out = out + gate[..., t:t + 1] * ref
            if t == 0 and not torch.is_grad_enabled():
                num = (gate[..., 0:1] * ref).norm()
                self.last_refine_ratio = float(num / (base.norm() + 1e-9))
        if not torch.is_grad_enabled():
            ga = gate.abs()
            self.last_gate_mean = float(ga.mean())
            self.last_gate_std = float(gate.std())
            self.last_hop_usage = [float(ga[..., t].mean()) for t in range(t_hops)]
            self.last_window_gate = ga.mean(dim=(1, 2, 3)).float().cpu()
        return self.out(self._merge_heads(out))


def attach_hop_adapters(net: nn.Module, *, max_hops: int = MAX_HOPS) -> dict:
    """Wrap every plain-softmax attention layer of ``net`` in place.

    Must be called AFTER the checkpoint is loaded and AFTER the base optimizer
    is built (shared tensors keep both valid). Returns an attachment report:
    attached block indices, skipped blocks by kind, and the new parameters in
    a FIXED deterministic order (ascending block index; weight then bias).
    """
    attached, skipped = [], {}
    new_params: list[nn.Parameter] = []
    for idx, blk in enumerate(net.blocks):
        inner = getattr(blk, "new", blk)
        attn = inner.attention
        if isinstance(attn, HopSoftmaxAttention):
            raise RuntimeError(f"block {idx} already wrapped")
        if type(attn) is SoftmaxAttention:
            wrapped = HopSoftmaxAttention.from_softmax(attn, max_hops=max_hops)
            wrapped = wrapped.to(next(attn.parameters()).device)
            wrapped.reset_hop_gate()   # .to() must not disturb the zero init
            inner.attention = wrapped
            attached.append(idx)
            new_params.extend([wrapped.hop_gate.weight, wrapped.hop_gate.bias])
        else:
            kind = type(attn).__name__
            skipped.setdefault(kind, []).append(idx)
    if not attached:
        raise RuntimeError("no plain-softmax attention layer found to wrap")
    added = int(sum(p.numel() for p in new_params))
    return {"attached_blocks": attached, "skipped_blocks": skipped,
            "new_params": new_params, "added_param_count": added,
            "max_hops": int(max_hops)}


def hop_extra_macs_per_token(*, seq_len: int, n_heads: int, head_dim: int,
                             n_wrapped: int, max_hops: int = MAX_HOPS) -> int:
    """Estimated extra MACs/token of the hop branch (dense-matmul accounting).

    Per wrapped layer: explicit W build (S*inner) + manual W@v (S*inner) +
    max_hops hop matmuls (S*inner each) + gate projection (inner*max_hops).
    """
    inner = n_heads * head_dim
    per_layer = (2 + max_hops) * seq_len * inner + inner * max_hops
    return int(n_wrapped * per_layer)


def gate_stats(net: nn.Module) -> dict:
    """Aggregate per-layer gate diagnostics (call right after an eval pass)."""
    layers = {}
    for idx, blk in enumerate(net.blocks):
        attn = getattr(getattr(blk, "new", blk), "attention", None)
        if isinstance(attn, HopSoftmaxAttention):
            layers[str(idx)] = {
                "gate_mean": attn.last_gate_mean,
                "gate_std": attn.last_gate_std,
                "hop_usage": list(attn.last_hop_usage),
                "refine_ratio": attn.last_refine_ratio,
            }
    return layers


def _hop_group_template(base_group: dict, params: list, *, weight_decay: float,
                        warmup: int) -> dict:
    """A new sf_normuon param group cloning the base group's hyperparams."""
    g = {k: v for k, v in base_group.items() if k != "params"}
    g["params"] = params
    g["weight_decay"] = float(weight_decay)
    g["warmup"] = int(warmup)
    return g


def register_hop_params(optimizer, new_params: list, *, warmup: int) -> dict:
    """Deterministically add the hop parameters to a restored sf_normuon.

    Two fresh groups mirroring the base convention: 2-D weights keep the base
    2-D group's weight_decay; 1-D biases get weight_decay=0. Both ramp their
    eta over ``warmup`` steps (the standing new-block policy) while every
    pre-existing group keeps its restored state untouched.
    """
    two_d = [p for p in new_params if p.ndim >= 2]
    one_d = [p for p in new_params if p.ndim < 2]
    base_g = optimizer.param_groups[0]
    added = []
    if two_d:
        optimizer.add_param_group(_hop_group_template(
            base_g, two_d, weight_decay=float(base_g["weight_decay"]),
            warmup=warmup))
        added.append({"ndim": 2, "n_params": len(two_d),
                      "weight_decay": float(base_g["weight_decay"]),
                      "warmup": int(warmup)})
    if one_d:
        optimizer.add_param_group(_hop_group_template(
            base_g, one_d, weight_decay=0.0, warmup=warmup))
        added.append({"ndim": 1, "n_params": len(one_d), "weight_decay": 0.0,
                      "warmup": int(warmup)})
    return {"added_groups": added, "total_groups": len(optimizer.param_groups)}
