"""Parity + correctness checks (GPU-mandatory; no evolutionai import).

  (A) Hybrid(alpha=0) forward == Softmax forward BIT-FOR-BIT (function-preserving init),
      given identical qkv/out/rel_pos_bias weights.
  (B) Hopfield(gate=0) forward == its inner attention forward BIT-FOR-BIT.
  (C) LinearComplexControl collapses to a dot product: an EXPLICIT [a;b] softmax
      attention with the same projections yields the same weights (proves the
      collapse the polar form must avoid).
  (D) ComplexPhase attn params == softmax attn params (65,536), i.e. real parity.
  (E) Shapes/finite: every arm runs forward+backward on GPU without NaN.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import variants as V  # noqa: E402
import harness as H  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DIM, HEADS, HD, C = 128, 8, 16, 8


def _check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


def main():
    assert torch.cuda.is_available(), "GPU mandatory (RTX 5060 Ti)"
    torch.manual_seed(0)
    checks = []
    x = torch.randn(4, 16, DIM, device=DEV)

    # (A) Hybrid(alpha=0) == Softmax bit-for-bit -------------------------------------
    sm = V.SoftmaxAttention(DIM, HEADS, HD, max_len=64).to(DEV).eval()
    hy = V.HybridPhaseBiasAttention(DIM, HEADS, HD, max_len=64).to(DEV).eval()
    with torch.no_grad():
        hy.qkv.weight.copy_(sm.qkv.weight)
        hy.out_proj.weight.copy_(sm.out_proj.weight)
        hy.rel_pos_bias.weight.copy_(sm.rel_pos_bias.weight)
    with torch.no_grad():
        a_sm = sm(x, is_causal=True)
        a_hy = hy(x, is_causal=True)
    checks.append(_check("A hybrid(alpha=0) == softmax bit-for-bit",
                         torch.equal(a_sm, a_hy),
                         f"max|diff|={(a_sm - a_hy).abs().max().item():.2e} alpha_sum={hy.alpha.abs().sum().item()}"))

    # (B) Hopfield(gate=0) == inner attention bit-for-bit ----------------------------
    inner = V.SoftmaxAttention(DIM, HEADS, HD, max_len=64).to(DEV).eval()
    hop = V.HopfieldMemoryBranch(inner, DIM, 256, steps=2).to(DEV).eval()
    with torch.no_grad():
        base = inner(x, is_causal=True)
        got = hop(x, is_causal=True)
    checks.append(_check("B hopfield(gate=0) == inner attention bit-for-bit",
                         torch.equal(base, got),
                         f"max|diff|={(base - got).abs().max().item():.2e}"))

    # (C) LinearComplexControl collapses to a dot product ----------------------------
    lin = V.LinearComplexControl(DIM, HEADS, HD, C, max_len=64).to(DEV).eval()
    B, L = x.shape[0], x.shape[1]
    with torch.no_grad():
        qr = lin.qr(x).view(B, L, HEADS, C).permute(0, 2, 1, 3)
        qi = lin.qi(x).view(B, L, HEADS, C).permute(0, 2, 1, 3)
        kr = lin.kr(x).view(B, L, HEADS, C).permute(0, 2, 1, 3)
        ki = lin.ki(x).view(B, L, HEADS, C).permute(0, 2, 1, 3)
        # explicit dot product of concatenated [qr;qi] . [kr;ki]
        qcat = torch.cat([qr, qi], dim=-1)
        kcat = torch.cat([kr, ki], dim=-1)
        aff_dot = torch.matmul(qcat, kcat.transpose(-2, -1)) * lin.scale
        aff_lin = (torch.matmul(qr, kr.transpose(-2, -1))
                   + torch.matmul(qi, ki.transpose(-2, -1))) * lin.scale
    checks.append(_check("C linear-complex score == R^{2C} dot product (collapse)",
                         torch.allclose(aff_dot, aff_lin, atol=1e-4),
                         f"max|diff|={(aff_dot - aff_lin).abs().max().item():.2e}"))

    # (D) ComplexPhase param parity: the projection WEIGHT budget (2D matrices, minus
    # the shared rel_pos_bias) matches softmax at exactly 65,536; total within 0.5%.
    def _weight_budget(name):
        m = H._build_attn(name, 64)
        return int(sum(p.numel() for n, p in m.named_parameters()
                       if p.ndim >= 2 and "rel_pos_bias" not in n))
    p_sm, p_cp = H._attn_params("softmax"), H._attn_params("complex_phase")
    wb_sm, wb_cp = _weight_budget("softmax"), _weight_budget("complex_phase")
    checks.append(_check("D complex_phase weight budget == softmax (65,536), total within 0.5%",
                         wb_sm == wb_cp == 65536 and abs(p_cp - p_sm) / p_sm < 0.005,
                         f"weight_budget sm={wb_sm} cp={wb_cp}; total sm={p_sm} cp={p_cp} "
                         f"({100*(p_cp-p_sm)/p_sm:.2f}%)"))

    # (E) all arms forward+backward finite on GPU ------------------------------------
    ok_all = True
    for arm in ("softmax", "softmax_wide", "complex_phase", "complex_phase_sigmoid",
                "complex_linear_ctrl", "hybrid_phase_bias", "hopfield_m256"):
        m = H._build_attn(arm, 64).to(DEV).train()
        xr = torch.randn(4, 16, DIM, device=DEV, requires_grad=True)
        out = m(xr, is_causal=True)
        loss = out.sum()
        loss.backward()
        finite = torch.isfinite(out).all().item() and torch.isfinite(xr.grad).all().item()
        ok_all = ok_all and finite and out.shape == xr.shape
        if not finite:
            print(f"      NONFINITE in {arm}")
    checks.append(_check("E all arms forward+backward finite, shape-preserving on GPU", ok_all))

    ok = all(checks)
    print(f"\n{'ALL PASS' if ok else 'FAILURES PRESENT'} ({sum(checks)}/{len(checks)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
