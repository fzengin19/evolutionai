"""Attention modules for the BP-refinement A/B (self-contained; no evolutionai import).

Both modules expose forward(x, is_causal) and cache (last_entropy, last_max_weight)
so the benchmark reads diagnostics uniformly.

Mechanism under test (backlog P1 "Softmax + One-Step Belief Propagation Refinement"):
  Standard attention is ONE round of message passing on the token graph: each query
  reads its relevant tokens once (out = W V, W = softmax weights). The BP-style
  refinement re-propagates those messages along the SAME graph one more time:
  W (W V) = W^2 V -- "what my relevant tokens found relevant" (a 2-hop read) --
  and adds it behind a learnable per-head gate:

      out = W V + lambda_t * W^{t+1} V      (t = 1 for this run)

  lambda init 0 -> BIT-IDENTICAL to SoftmaxAttention at step 0 (function-preserving;
  asserted in test_parity.py). If the refinement carries signal, lambda must move
  away from 0; if it stays ~0 the mechanism is inert -- that is itself a verdict.

Causality note: the causal mask sets masked logits to -inf, so softmax gives EXACT
zeros above the diagonal; W is strictly lower-triangular and so is any power W^t.
The 2-hop term therefore cannot leak future tokens (also asserted in the parity test).

Parameter cost: one scalar per head per refinement step (8 per block here) --
negligible. The honest capacity control is therefore FLOP-matched, not param-matched:
see _WIDE_DELTA in real_benchmark.py.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _rel_pos_bias_module(max_len: int, num_heads: int) -> nn.Embedding:
    emb = nn.Embedding(2 * max_len, num_heads)
    nn.init.constant_(emb.weight, 0.0)
    return emb


def _apply_rel_bias(affinity: torch.Tensor, rel_pos_bias: nn.Embedding,
                    max_len: int, L: int) -> torch.Tensor:
    q_idx = torch.arange(L, device=affinity.device).unsqueeze(1)
    k_idx = torch.arange(L, device=affinity.device).unsqueeze(0)
    rel_idx = (q_idx - k_idx) + max_len
    rel_bias = rel_pos_bias(rel_idx).permute(2, 0, 1).unsqueeze(0)  # [1,H,L,L]
    return affinity + rel_bias


def _causal_mask(affinity: torch.Tensor, L: int) -> torch.Tensor:
    mask = torch.triu(
        torch.full((L, L), float("-inf"), device=affinity.device, dtype=affinity.dtype),
        diagonal=1)
    return affinity + mask


def _record_stats(module, weights: torch.Tensor) -> None:
    with torch.no_grad():
        ent = -torch.sum(weights * torch.log(weights + 1e-9), dim=-1)
        module.last_entropy = ent.mean().item()
        module.last_max_weight = weights[:, :, -1, :].max().item()


class SoftmaxAttention(nn.Module):
    """Standard dot-product self-attention with relative position bias (the control).

    Field names (qkv, out_proj, rel_pos_bias) are shared with BPRefineAttention so a
    state_dict trunk copy aligns the two arms bit-for-bit (CRN)."""

    def __init__(self, dim: int, num_heads: int, head_dim: int, max_len: int = 8192):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, head_dim
        self.inner = num_heads * head_dim
        self.max_len = max_len
        self.qkv = nn.Linear(dim, 3 * self.inner, bias=False)
        self.out_proj = nn.Linear(self.inner, dim, bias=False)
        self.scale = 1.0 / math.sqrt(head_dim)
        self.rel_pos_bias = _rel_pos_bias_module(max_len, num_heads)
        self.last_weights = None
        self.last_entropy = 0.0
        self.last_max_weight = 0.0

    def forward(self, x, is_causal: bool = True):
        B, L, _ = x.shape
        H, D = self.num_heads, self.head_dim
        qkv = self.qkv(x).view(B, L, 3, H, D)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2) * self.scale
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        affinity = torch.matmul(q, k.transpose(-2, -1))
        affinity = _apply_rel_bias(affinity, self.rel_pos_bias, self.max_len, L)
        if is_causal:
            affinity = _causal_mask(affinity, L)
        weights = torch.softmax(affinity, dim=-1)
        if not torch.is_grad_enabled():   # diagnostics only at eval time (cheap steps)
            self.last_weights = weights
            _record_stats(self, weights)
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, L, self.inner)
        return self.out_proj(out)


class BPRefineAttention(nn.Module):
    """Softmax attention + t-step message refinement over the attention graph.

        base = W V
        ref_1 = W base, ref_2 = W ref_1, ...
        out  = out_proj(base + sum_t lambda_t * ref_t)

    lambda_t: per-head scalar, init 0 (exact softmax at step 0). Diagnostics:
    last_refine_ratio = ||lambda_1 * ref_1|| / ||base|| -- how much of the output the
    model actually takes from the 2-hop read (the multi-hop contribution proxy)."""

    def __init__(self, dim: int, num_heads: int, head_dim: int, max_len: int = 8192,
                 refine_steps: int = 1):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, head_dim
        self.inner = num_heads * head_dim
        self.max_len = max_len
        self.refine_steps = refine_steps
        self.qkv = nn.Linear(dim, 3 * self.inner, bias=False)
        self.out_proj = nn.Linear(self.inner, dim, bias=False)
        self.scale = 1.0 / math.sqrt(head_dim)
        self.rel_pos_bias = _rel_pos_bias_module(max_len, num_heads)
        # One gate per head per refinement step; init 0 == exact softmax.
        self.refine_lambda = nn.Parameter(torch.zeros(refine_steps, num_heads))
        self.last_weights = None
        self.last_entropy = 0.0
        self.last_max_weight = 0.0
        self.last_refine_ratio = 0.0

    def forward(self, x, is_causal: bool = True):
        B, L, _ = x.shape
        H, D = self.num_heads, self.head_dim
        qkv = self.qkv(x).view(B, L, 3, H, D)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2) * self.scale
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        affinity = torch.matmul(q, k.transpose(-2, -1))
        affinity = _apply_rel_bias(affinity, self.rel_pos_bias, self.max_len, L)
        if is_causal:
            affinity = _causal_mask(affinity, L)
        weights = torch.softmax(affinity, dim=-1)  # strictly causal: exact 0 above diag
        diag = not torch.is_grad_enabled()         # diagnostics only at eval time
        if diag:
            self.last_weights = weights
            _record_stats(self, weights)

        base = torch.matmul(weights, v)            # [B,H,L,D] -- 1-hop read
        out = base
        ref = base
        for t in range(self.refine_steps):
            ref = torch.matmul(weights, ref)       # (t+2)-hop read along the same graph
            out = out + self.refine_lambda[t].view(1, H, 1, 1) * ref
            if t == 0 and diag:
                num = (self.refine_lambda[0].view(1, H, 1, 1) * ref).norm()
                self.last_refine_ratio = (num / (base.norm() + 1e-9)).item()
        out = out.transpose(1, 2).contiguous().view(B, L, self.inner)
        return self.out_proj(out)

    def knob_value(self) -> float:
        return float(self.refine_lambda.detach().abs().mean().item())


class AdaptiveRefineAttention(nn.Module):
    """Softmax attention + CONTENT-GATED multi-hop refinement (user idea, 2026-07-09).

    Instead of a fixed hop count, the model decides PER TOKEN how much of each extra
    hop to use, up to max_hops:

        base  = W V
        ref_t = W^{t+1} V                       (t = 1..max_hops)
        gate  = tanh(gate_proj(x))              [B,L,H,max_hops], content-dependent
        out   = out_proj(base + sum_t gate[...,t] * ref_t)

    gate_proj is ZERO-initialized (weight AND bias) -> at step 0 every gate is
    exactly 0 and the module is BIT-IDENTICAL to SoftmaxAttention. Easy text can
    keep the gates shut (plain softmax); hard text can open up to max_hops reads.
    tanh bounds each gate to (-1, 1) for stability.

    Diagnostics: last_hop_usage = mean |gate| per hop (does the model actually use
    depth, and how much of it?); knob_value = overall mean |gate|.
    """

    def __init__(self, dim: int, num_heads: int, head_dim: int, max_len: int = 8192,
                 max_hops: int = 4):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, head_dim
        self.inner = num_heads * head_dim
        self.max_len = max_len
        self.max_hops = max_hops
        self.qkv = nn.Linear(dim, 3 * self.inner, bias=False)
        self.out_proj = nn.Linear(self.inner, dim, bias=False)
        self.scale = 1.0 / math.sqrt(head_dim)
        self.rel_pos_bias = _rel_pos_bias_module(max_len, num_heads)
        self.gate_proj = nn.Linear(dim, num_heads * max_hops)
        self.reset_knob_params()
        self.last_weights = None
        self.last_entropy = 0.0
        self.last_max_weight = 0.0
        self.last_refine_ratio = 0.0
        self.last_hop_usage = [0.0] * max_hops
        self.last_gate_std = 0.0

    def reset_knob_params(self) -> None:
        """Zero the gate projection. Called again AFTER the harness's global GPT-2
        init sweep (which would otherwise clobber the function-preserving zeros)."""
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(self, x, is_causal: bool = True):
        B, L, _ = x.shape
        H, D, T = self.num_heads, self.head_dim, self.max_hops
        qkv = self.qkv(x).view(B, L, 3, H, D)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2) * self.scale
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        affinity = torch.matmul(q, k.transpose(-2, -1))
        affinity = _apply_rel_bias(affinity, self.rel_pos_bias, self.max_len, L)
        if is_causal:
            affinity = _causal_mask(affinity, L)
        weights = torch.softmax(affinity, dim=-1)  # strictly causal: exact 0 above diag
        diag = not torch.is_grad_enabled()         # diagnostics only at eval time
        if diag:
            self.last_weights = weights
            _record_stats(self, weights)

        gate = torch.tanh(self.gate_proj(x)).view(B, L, H, T).permute(0, 2, 1, 3)  # [B,H,L,T]
        base = torch.matmul(weights, v)            # [B,H,L,D]
        out = base
        ref = base
        for t in range(T):
            ref = torch.matmul(weights, ref)       # (t+2)-hop read along the same graph
            out = out + gate[..., t:t + 1] * ref
            if t == 0 and diag:
                num = (gate[..., 0:1] * ref).norm()
                self.last_refine_ratio = (num / (base.norm() + 1e-9)).item()
        if diag:
            self.last_hop_usage = [gate[..., t].abs().mean().item() for t in range(T)]
            # Content-selectivity: if gates vary across tokens the model CHOOSES when
            # to hop; ~0 std at high mean == blindly always-on (tanh saturated).
            self.last_gate_std = gate.abs().std().item()
        out = out.transpose(1, 2).contiguous().view(B, L, self.inner)
        return self.out_proj(out)

    def knob_value(self) -> float:
        return float(sum(self.last_hop_usage) / len(self.last_hop_usage))
