"""Attention / memory modules for the phase-memory ablation (self-contained; no
evolutionai import). Every module exposes the same forward(x, is_causal) interface
and caches (last_entropy, last_max_weight) so the harness can read diagnostics
uniformly. Phase modules add phase diagnostics.

Design (from the advisor review of the prior GFA run):
  - ComplexPhaseAttention uses a POLAR score A_q A_k cos(dtheta) summed over complex
    dims -- the non-collapsing complex form. A plain linear real/imag score collapses
    to a dot product; that collapse is provided as LinearComplexControl and is used
    as a harness-fairness sanity check (it MUST tie softmax).
  - HybridPhaseBias keeps the full softmax backbone and adds alpha*phase_bias with
    alpha init 0 -> exact softmax at step 0 (function-preserving).
  - HopfieldMemoryBranch is a SEPARATE branch (not a replacement) with a residual
    gate init 0 -> function-preserving; lead with M=256 (param-fair).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    """Standard dot-product self-attention with relative position bias (the control)."""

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
        self.last_weights = weights
        _record_stats(self, weights)
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, L, self.inner)
        return self.out_proj(out)


class HybridPhaseBiasAttention(nn.Module):
    """Softmax backbone + learnable phase bias: logits = qk + alpha * (A_q A_k cos dtheta).

    alpha init 0 -> at step 0 this is BIT-IDENTICAL to SoftmaxAttention (asserted in
    the parity test). The learned alpha per head is the primary knob-growth readout.
    """

    def __init__(self, dim: int, num_heads: int, head_dim: int, max_len: int = 8192):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, head_dim
        self.inner = num_heads * head_dim
        self.max_len = max_len
        self.qkv = nn.Linear(dim, 3 * self.inner, bias=False)
        self.out_proj = nn.Linear(self.inner, dim, bias=False)
        self.scale = 1.0 / math.sqrt(head_dim)
        self.rel_pos_bias = _rel_pos_bias_module(max_len, num_heads)
        # Phase-bias module (per-head scalar amplitude + phase).
        self.amp_q = nn.Linear(dim, num_heads, bias=False)
        self.amp_k = nn.Linear(dim, num_heads, bias=False)
        self.phase_q = nn.Linear(dim, num_heads)
        self.phase_k = nn.Linear(dim, num_heads)
        self.alpha = nn.Parameter(torch.zeros(num_heads))  # knob: init 0 == softmax
        self.last_weights = None
        self.last_entropy = 0.0
        self.last_max_weight = 0.0
        nn.init.uniform_(self.phase_q.weight, -0.02, 0.02)
        nn.init.uniform_(self.phase_q.bias, -1.0, 1.0)
        nn.init.uniform_(self.phase_k.weight, -0.02, 0.02)
        nn.init.uniform_(self.phase_k.bias, -1.0, 1.0)

    def forward(self, x, is_causal: bool = True):
        B, L, _ = x.shape
        H, D = self.num_heads, self.head_dim
        qkv = self.qkv(x).view(B, L, 3, H, D)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2) * self.scale
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        affinity = torch.matmul(q, k.transpose(-2, -1))  # [B,H,L,L]

        # Phase bias term. Shapes -> [B,H,L,1] so broadcasting builds [B,H,L,L].
        Aq = F.softplus(self.amp_q(x)).transpose(1, 2).unsqueeze(-1)      # [B,H,L,1]
        Ak = F.softplus(self.amp_k(x)).transpose(1, 2).unsqueeze(-1)      # [B,H,L,1]
        Pq = (torch.tanh(self.phase_q(x)) * math.pi).transpose(1, 2).unsqueeze(-1)
        Pk = (torch.tanh(self.phase_k(x)) * math.pi).transpose(1, 2).unsqueeze(-1)
        amp = Aq * Ak.transpose(-2, -1)                                   # [B,H,L,L]
        cos = torch.cos(Pq - Pk.transpose(-2, -1))                        # [B,H,L,L]
        phase_bias = amp * cos
        affinity = affinity + self.alpha.view(1, H, 1, 1) * phase_bias

        affinity = _apply_rel_bias(affinity, self.rel_pos_bias, self.max_len, L)
        if is_causal:
            affinity = _causal_mask(affinity, L)
        weights = torch.softmax(affinity, dim=-1)
        self.last_weights = weights
        _record_stats(self, weights)
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, L, self.inner)
        return self.out_proj(out)

    def knob_value(self) -> float:
        return float(self.alpha.detach().abs().mean().item())


class ComplexPhaseAttention(nn.Module):
    """Polar complex attention: score_ij = sum_c A_qi[c] A_kj[c] cos(theta_qi[c]-theta_kj[c]).

    This equals Re(sum_c z_q conj z_k) with z = A e^{i theta}. Per-dim phase summed
    over complex dims gives genuine interference (NOT a collapsed dot product). No
    spatial distance / per-token frequency term (that is what distinguishes it from
    the prior distance/cos GFA). Optional non-competing sigmoid gate ablation.

    Param match: complex_dim C=8, head_dim_v=16 -> amp/phase q,k (4*dim*H*C) +
    v + out == 65,536, matching the softmax attention budget.
    """

    def __init__(self, dim: int, num_heads: int, head_dim: int, complex_dim: int,
                 max_len: int = 8192, score_norm: str = "softmax"):
        super().__init__()
        assert score_norm in ("softmax", "sigmoid")
        self.dim, self.num_heads, self.head_dim = dim, num_heads, head_dim
        self.complex_dim = complex_dim
        self.inner = num_heads * head_dim
        self.max_len = max_len
        self.score_norm = score_norm
        HC = num_heads * complex_dim
        self.amp_q = nn.Linear(dim, HC, bias=False)
        self.amp_k = nn.Linear(dim, HC, bias=False)
        self.phase_q = nn.Linear(dim, HC)
        self.phase_k = nn.Linear(dim, HC)
        self.v_proj = nn.Linear(dim, self.inner, bias=False)
        self.out_proj = nn.Linear(self.inner, dim, bias=False)
        self.logit_scale = nn.Parameter(torch.ones(num_heads))
        self.rel_pos_bias = _rel_pos_bias_module(max_len, num_heads)
        self.last_weights = None
        self.last_entropy = 0.0
        self.last_max_weight = 0.0
        self.last_phase_norm = 0.0
        self.last_phase_var = 0.0
        self.last_phase_collapse = 0.0
        nn.init.uniform_(self.phase_q.weight, -0.02, 0.02)
        nn.init.uniform_(self.phase_q.bias, -1.0, 1.0)
        nn.init.uniform_(self.phase_k.weight, -0.02, 0.02)
        nn.init.uniform_(self.phase_k.bias, -1.0, 1.0)

    def forward(self, x, is_causal: bool = True):
        B, L, _ = x.shape
        H, C, D = self.num_heads, self.complex_dim, self.head_dim
        Aq = F.softplus(self.amp_q(x)).view(B, L, H, C).permute(0, 2, 1, 3)  # [B,H,L,C]
        Ak = F.softplus(self.amp_k(x)).view(B, L, H, C).permute(0, 2, 1, 3)
        Pq = (torch.tanh(self.phase_q(x)) * math.pi).view(B, L, H, C).permute(0, 2, 1, 3)
        Pk = (torch.tanh(self.phase_k(x)) * math.pi).view(B, L, H, C).permute(0, 2, 1, 3)

        # z = A e^{i theta}; Re(sum_c z_q conj z_k) = sum_c A_q A_k cos(dtheta).
        # Expand via real/imag so it is two matmuls (no [B,H,L,L,C] tensor):
        #   sum_c (Aq cosPq)(Ak cosPk) + (Aq sinPq)(Ak sinPk).
        qr, qi = Aq * torch.cos(Pq), Aq * torch.sin(Pq)   # [B,H,L,C]
        kr, ki = Ak * torch.cos(Pk), Ak * torch.sin(Pk)
        affinity = torch.matmul(qr, kr.transpose(-2, -1)) + torch.matmul(qi, ki.transpose(-2, -1))
        affinity = affinity * F.softplus(self.logit_scale).view(1, H, 1, 1)

        affinity = _apply_rel_bias(affinity, self.rel_pos_bias, self.max_len, L)
        if is_causal:
            affinity = _causal_mask(affinity, L)

        if self.score_norm == "softmax":
            weights = torch.softmax(affinity, dim=-1)
        else:  # non-competing smooth gate; row-normalize for a convex read-out
            gate = torch.sigmoid(affinity)
            if is_causal:
                gate = torch.tril(gate)
            weights = gate / (gate.sum(dim=-1, keepdim=True) + 1e-6)
        self.last_weights = weights
        _record_stats(self, weights)
        self._record_phase(Pq)

        v = self.v_proj(x).view(B, L, H, D).transpose(1, 2)
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, L, self.inner)
        return self.out_proj(out)

    def _record_phase(self, Pq: torch.Tensor) -> None:
        with torch.no_grad():
            self.last_phase_norm = Pq.norm(dim=-1).mean().item()
            self.last_phase_var = Pq.var(dim=2).mean().item()  # var across tokens
            # Circular concentration R = |mean(e^{i theta})| over tokens; ->1 = collapse.
            zr = torch.cos(Pq).mean(dim=2)
            zi = torch.sin(Pq).mean(dim=2)
            self.last_phase_collapse = torch.sqrt(zr * zr + zi * zi).mean().item()


class LinearComplexControl(nn.Module):
    """Linear real/imag complex score -- provably collapses to a dot product.

    q,k projected to (real, imag) by plain linear maps; Re(sum z_q conj z_k) =
    sum(qr kr + qi ki) is exactly a dot product in R^{2*complex_dim}. This arm exists
    ONLY as a harness-fairness sanity check: it must TIE softmax within paired noise.
    If it does not, the harness has an unfairness bug (init/data/param mismatch).
    """

    def __init__(self, dim: int, num_heads: int, head_dim: int, complex_dim: int,
                 max_len: int = 8192):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = dim, num_heads, head_dim
        self.complex_dim = complex_dim
        self.inner = num_heads * head_dim
        self.max_len = max_len
        HC = num_heads * complex_dim
        self.qr = nn.Linear(dim, HC, bias=False)
        self.qi = nn.Linear(dim, HC, bias=False)
        self.kr = nn.Linear(dim, HC, bias=False)
        self.ki = nn.Linear(dim, HC, bias=False)
        self.v_proj = nn.Linear(dim, self.inner, bias=False)
        self.out_proj = nn.Linear(self.inner, dim, bias=False)
        self.scale = 1.0 / math.sqrt(complex_dim)
        self.rel_pos_bias = _rel_pos_bias_module(max_len, num_heads)
        self.last_weights = None
        self.last_entropy = 0.0
        self.last_max_weight = 0.0

    def forward(self, x, is_causal: bool = True):
        B, L, _ = x.shape
        H, C, D = self.num_heads, self.complex_dim, self.head_dim
        qr = self.qr(x).view(B, L, H, C).permute(0, 2, 1, 3)
        qi = self.qi(x).view(B, L, H, C).permute(0, 2, 1, 3)
        kr = self.kr(x).view(B, L, H, C).permute(0, 2, 1, 3)
        ki = self.ki(x).view(B, L, H, C).permute(0, 2, 1, 3)
        affinity = (torch.matmul(qr, kr.transpose(-2, -1))
                    + torch.matmul(qi, ki.transpose(-2, -1))) * self.scale
        affinity = _apply_rel_bias(affinity, self.rel_pos_bias, self.max_len, L)
        if is_causal:
            affinity = _causal_mask(affinity, L)
        weights = torch.softmax(affinity, dim=-1)
        self.last_weights = weights
        _record_stats(self, weights)
        v = self.v_proj(x).view(B, L, H, D).transpose(1, 2)
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, L, self.inner)
        return self.out_proj(out)


class HopfieldMemoryBranch(nn.Module):
    """Modern-Hopfield associative memory as a SEPARATE branch (not a replacement).

    out = x + gate * relax(x); gate init 0 -> function-preserving at step 0.
    relax: iterate xi <- softmax(beta * (xi W_q) M^T) M for T steps, then project.
    Wraps an inner attention module so the layer keeps its normal attention AND gains
    a memory branch. Lead with M=256 (param-fair vs the 65k attention budget).
    """

    def __init__(self, inner_attn: nn.Module, dim: int, mem_slots: int,
                 steps: int = 1, beta: float | None = None):
        super().__init__()
        self.attn = inner_attn
        self.dim = dim
        self.mem_slots = mem_slots
        self.steps = steps
        self.beta = beta if beta is not None else 1.0 / math.sqrt(dim)
        self.memory = nn.Parameter(torch.randn(mem_slots, dim) * (1.0 / math.sqrt(dim)))
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))  # knob: init 0 == pure attention
        # Mirror the inner module's diagnostic caches so the harness reads uniformly.
        self.last_weights = None
        self.last_entropy = 0.0
        self.last_max_weight = 0.0

    def forward(self, x, is_causal: bool = True):
        attn_out = self.attn(x, is_causal=is_causal)
        self.last_weights = self.attn.last_weights
        self.last_entropy = self.attn.last_entropy
        self.last_max_weight = self.attn.last_max_weight
        xi = self.q_proj(x)
        for _ in range(self.steps):
            scores = torch.matmul(xi, self.memory.t()) * self.beta  # [B,L,M]
            assoc = torch.softmax(scores, dim=-1)
            xi = torch.matmul(assoc, self.memory)                   # [B,L,dim]
        return attn_out + self.gate * xi

    def knob_value(self) -> float:
        return float(self.gate.detach().abs().mean().item())
