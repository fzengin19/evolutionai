"""Fairness / correctness gates for the BP-refinement A/B. All must PASS before any
benchmark number is read. GPU mandatory.

  A. Function preservation: BPRefine(lambda=0) AND AdaptiveRefine(gate=0) are
     BIT-IDENTICAL to SoftmaxAttention after the trunk copy (module level AND full
     RealLM level -- the LM-level check also catches the global init sweep
     clobbering the zero-init gates).
  B. Causality: perturbing a FUTURE token never changes past outputs -- every
     multi-hop term W^t V must stay strictly lower-triangular.
  C. Gradient liveness: at the zero-init point the knobs (lambda / gate_proj)
     still RECEIVE nonzero gradients (the knob can move away from 0).
  D. FLOP-match bookkeeping: wide_delta formula == 2048 (seq1024, matched to the
     adaptive arm's MAX_HOPS worst case); per-arm param counts verified.
  E. All arms produce finite forward+backward on GPU (bf16 autocast).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import real_benchmark as RB
import variants as V

DEV = torch.device("cuda")
torch.manual_seed(0)


def _copy_shared(dst, src):
    sd = dst.state_dict()
    for k, v in src.state_dict().items():
        if k in sd and sd[k].shape == v.shape:
            sd[k].copy_(v)


def test_a_function_preservation():
    sm = V.SoftmaxAttention(RB.DIM, RB.NUM_HEADS, RB.HEAD_DIM, max_len=RB.SEQ_LEN).to(DEV)
    x = torch.randn(2, RB.SEQ_LEN, RB.DIM, device=DEV)
    for cls, kw in ((V.BPRefineAttention, {"refine_steps": 1}),
                    (V.AdaptiveRefineAttention, {"max_hops": RB.MAX_HOPS})):
        m = cls(RB.DIM, RB.NUM_HEADS, RB.HEAD_DIM, max_len=RB.SEQ_LEN, **kw).to(DEV)
        _copy_shared(m, sm)
        with torch.no_grad():
            assert torch.equal(sm(x), m(x)), f"{cls.__name__} module bit parity FAILED"

    torch.manual_seed(7)
    ref = RB.build_model("softmax")
    ref_sd = {k: v.clone() for k, v in ref.state_dict().items()}
    xi = torch.randint(0, RB.VOCAB, (2, RB.SEQ_LEN), device=DEV)
    for arm in ("bp_refine_t1", "bp_adaptive_t4"):
        torch.manual_seed(7)
        m = RB.build_model(arm)
        RB.copy_trunk(m, ref_sd)
        with torch.no_grad():
            assert torch.equal(ref(xi), m(xi)), f"{arm} RealLM bit parity FAILED"
    print("A. function preservation (zero-knob == softmax, bit-for-bit, both arms): PASS")


def test_b_causality():
    for cls, kw, knob_on in (
            (V.BPRefineAttention, {"refine_steps": 2},
             lambda m: m.refine_lambda.fill_(0.7)),
            (V.AdaptiveRefineAttention, {"max_hops": RB.MAX_HOPS},
             lambda m: m.gate_proj.weight.uniform_(-0.5, 0.5))):
        m = cls(RB.DIM, RB.NUM_HEADS, RB.HEAD_DIM, max_len=RB.SEQ_LEN, **kw).to(DEV)
        with torch.no_grad():
            knob_on(m)   # force the multi-hop terms ON
        x = torch.randn(1, 64, RB.DIM, device=DEV)
        with torch.no_grad():
            y1 = m(x)
            x2 = x.clone()
            x2[0, 40:, :] += 10.0          # perturb only future positions
            y2 = m(x2)
        assert torch.equal(y1[0, :40], y2[0, :40]), \
            f"{cls.__name__}: future token leaked into past output"
    print("B. causality (multi-hop terms cannot read the future, both arms): PASS")


def test_c_knob_gradient():
    x = torch.randn(2, 64, RB.DIM, device=DEV)
    bp = V.BPRefineAttention(RB.DIM, RB.NUM_HEADS, RB.HEAD_DIM, max_len=RB.SEQ_LEN,
                             refine_steps=1).to(DEV)
    bp(x).square().mean().backward()
    g = bp.refine_lambda.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    ad = V.AdaptiveRefineAttention(RB.DIM, RB.NUM_HEADS, RB.HEAD_DIM,
                                   max_len=RB.SEQ_LEN, max_hops=RB.MAX_HOPS).to(DEV)
    ad(x).square().mean().backward()
    gw = ad.gate_proj.weight.grad
    assert gw is not None and torch.isfinite(gw).all() and gw.abs().sum() > 0, \
        "gate_proj receives no gradient at init -- knob frozen shut"
    print(f"C. knob gradients alive at zero-init (lambda {g.abs().mean():.2e}, "
          f"gate {gw.abs().mean():.2e}): PASS")


def test_d_budgets():
    assert RB.WIDE_DELTA == 2048, RB.WIDE_DELTA
    sm = RB._attn_param_count("softmax")
    bp = RB._attn_param_count("bp_refine_t1")
    ad = RB._attn_param_count("bp_adaptive_t4")
    assert bp - sm == RB.NUM_HEADS, (sm, bp)
    gate_params = RB.DIM * RB.NUM_HEADS * RB.MAX_HOPS + RB.NUM_HEADS * RB.MAX_HOPS
    assert ad - sm == gate_params, (sm, ad, gate_params)
    tot = {a: RB.count_params(RB.build_model(a))
           for a in ("softmax", "softmax_wide", "bp_refine_t1", "bp_adaptive_t4")}
    wide_extra = RB.N_BLOCKS * RB.WIDE_DELTA * (2 * RB.DIM + 1)
    assert tot["softmax_wide"] - tot["softmax"] == wide_extra, tot
    assert tot["bp_adaptive_t4"] - tot["softmax"] == RB.N_BLOCKS * gate_params, tot
    print(f"D. budgets: attn +{bp - sm} (t1) +{ad - sm} (adaptive/block) | "
          f"wide +{wide_extra} | totals {tot}: PASS")


def test_e_finite():
    xi = torch.randint(0, RB.VOCAB, (4, RB.SEQ_LEN), device=DEV)
    for arm in ("softmax", "softmax_wide", "bp_refine_t1", "bp_adaptive_t4"):
        torch.manual_seed(1)
        m = RB.build_model(arm)
        with torch.no_grad():                      # exercise the refinement branches
            for b in m.blocks:
                if hasattr(b.attn, "refine_lambda"):
                    b.attn.refine_lambda.uniform_(-0.5, 0.5)
                if hasattr(b.attn, "gate_proj"):
                    b.attn.gate_proj.weight.uniform_(-0.5, 0.5)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m(xi).view(-1, RB.VOCAB).float(), xi.view(-1))
        loss.backward()
        assert torch.isfinite(loss), arm
        assert all(torch.isfinite(p.grad).all() for p in m.parameters()
                   if p.grad is not None), arm
    print("E. finite forward+backward on GPU, all arms: PASS")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "GPU mandatory"
    test_a_function_preservation()
    test_b_causality()
    test_c_knob_gradient()
    test_d_budgets()
    test_e_finite()
    print("\nALL PARITY GATES PASS")
