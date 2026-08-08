"""Sigmoid-fix acceptance -- GPU, the full campaign path after the bias repair.

Validates the repaired `sigmoid` attention axis (causal-aware -log(t+1) bias,
see ../findings.md) exactly the way `gdn` was accepted:

  (A) axis contract at scale-1 dims (3-D/4-D forwards, finite outputs, grads
      reach every parameter) PLUS the pathology regression: output RMS must be
      within 4x of softmax with identical weights (was 33.6x before the fix);
  (B) CAUSALITY: perturbing tokens >= t leaves outputs < t bit-unchanged
      (the new per-row bias must not leak future positions);
  (C) dock_and_check on a FRESH scale-1 base (depth 1 and 2): identity_pass,
      gate_delta under the CALIBRATED eps (the exact signal that quarantined
      151/151 sigmoid candidates in Gen-0), commit parity, topology lock;
  (D) a REAL N=20 CRN probe on the scale-1 base with the campaign batch plan:
      calibrated objective rules flag NOTHING, island alive every step.

Run from the repo root.
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROBE_CODE = Path(__file__).resolve().parents[2] / "2026-07-06-probe-discrimination/code"
for _p in (str(Path(__file__).resolve().parents[4]), str(_PROBE_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

import autonomous_data_loop as ADL  # noqa: E402
import metrics as M  # noqa: E402
import scale_profile as SPR  # noqa: E402
from base_loader import load_base, resolve_base_ckpt  # noqa: E402
from inject import dock_and_check  # noqa: E402
from legos import Candidate, _layer, _pos_for  # noqa: E402
from phase1_gonogo import _evaluate  # noqa: E402
from train_scaled_base import scaled_spec  # noqa: E402

from evolutionai.core.interfaces.lego import GATE_PLASTIC, LegoSpec  # noqa: E402
from evolutionai.model.axes.attention.softmax import SoftmaxAttention  # noqa: E402
from evolutionai.model.registry import AxisRegistry  # noqa: E402

THRESHOLDS = (_PROBE_CODE.parent
              / "results/scale_1/threshold_calibration_v2_N50.json")


def _sigmoid_candidate(depth: int) -> Candidate:
    name = f"sigmoidfix_d{depth}"
    layers = tuple(_layer("sigmoid", _pos_for("sigmoid")) for _ in range(depth))
    return Candidate(name, "reasonable",
                     LegoSpec(name=name, layers=layers, gate_type=GATE_PLASTIC))


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA yok -- bu accept GPU-zorunlu (proje kurali).")
        return 1
    device = "cuda"
    torch.manual_seed(0)
    scale_profile = SPR.resolve_scale(1)
    _resolved, spec = scaled_spec(1)
    ckpt = resolve_base_ckpt(ADL._resolve_ckpt_dir(scale_profile, None))  # noqa: SLF001
    thr = ADL.resolve_thresholds(dry_run=False, thresholds_path=THRESHOLDS,
                                 scale_profile=scale_profile)

    # (A) axis contract + scale regression ----------------------------------------------
    reg = AxisRegistry.default()
    axis = reg.build_attention("sigmoid", dim=spec.dim, n_heads=spec.n_heads,
                               head_dim=spec.head_dim, qk_norm=True).to(device)
    x3 = torch.randn(2, int(spec.seq_len), spec.dim, device=device)
    x3 = x3 / x3.pow(2).mean(-1, keepdim=True).sqrt()
    x4 = torch.randn(2, spec.n_heads, int(spec.seq_len), spec.head_dim, device=device)
    o3 = axis(x3, None)
    o4 = axis(x4, None)
    o3.float().sum().backward()
    dead = [n for n, p in axis.named_parameters()
            if p.grad is None or not torch.isfinite(p.grad).all()]
    soft = SoftmaxAttention(dim=spec.dim, n_heads=spec.n_heads,
                            head_dim=spec.head_dim, qk_norm=True).to(device)
    soft.load_state_dict(axis.state_dict())
    with torch.no_grad():
        rms_sig = float(o3.float().pow(2).mean().sqrt())
        rms_soft = float(soft(x3, None).float().pow(2).mean().sqrt())
    ratio = rms_sig / max(rms_soft, 1e-8)
    ok_a = (o3.shape == x3.shape and o4.shape == x4.shape
            and bool(torch.isfinite(o3).all()) and bool(torch.isfinite(o4).all())
            and not dead and ratio <= 4.0)
    print(f"(A) contract + scale vs softmax  : {'PASS' if ok_a else 'FAIL'}"
          f"  (rms_ratio={ratio:.2f}x, dead={dead[:3]})")

    # (B) causality ----------------------------------------------------------------------
    t_cut = int(spec.seq_len) // 2
    x3b = x3.clone()
    x3b[:, t_cut:] += 1.0
    with torch.no_grad():
        o_ref = axis(x3, None)
        o_pert = axis(x3b, None)
    pre = float((o_ref[:, :t_cut] - o_pert[:, :t_cut]).abs().max())
    post = float((o_ref[:, t_cut:] - o_pert[:, t_cut:]).abs().max())
    ok_b = pre == 0.0 and post > 0.0
    print(f"(B) causality (no future leak)   : {'PASS' if ok_b else 'FAIL'}"
          f"  (pre-diff={pre:.3e}, post-diff={post:.3e})")

    # (C) dock on fresh scale-1 base -------------------------------------------------------
    ok_c = True
    for depth in (1, 2):
        cand = _sigmoid_candidate(depth)
        net, _extra = load_base(ckpt, spec, device=device)
        r = dock_and_check(cand, net, spec)
        good = (r.construct_error is None and r.identity_pass is True
                and r.gate_delta is not None and r.gate_delta <= thr.gate_delta_eps
                and r.commit_parity is True and r.topology_ok is True)
        ok_c = ok_c and good
        print(f"    [dock] {cand.name}: identity={r.identity_pass} "
              f"gate_delta={r.gate_delta:.3e} (eps={thr.gate_delta_eps:.3e}) "
              f"parity={r.commit_parity} topo={r.topology_ok} "
              f"island_params={r.n_island}  ({'ok' if good else 'BAD'})")
        del net
        torch.cuda.empty_cache()
    print(f"(C) dock_and_check scale-1 base  : {'PASS' if ok_c else 'FAIL'}")

    # (D) real N=20 CRN probe via the EXACT campaign path ----------------------------------
    cand = _sigmoid_candidate(1)
    batch = SPR.probe_micro_batch_for(scale_profile.scale)
    tel, _extra = _evaluate(cand, ckpt, 20, spec, device, batch)
    brk, flags, reason = M.objective_broken(tel, thr)
    grads = tel["island_grad_rms_series"]
    alive = all(g is not None and g > 0 for g in grads)
    deltas = tel["crn_delta_series"]
    finite = all(d == d and abs(d) < 1e6 for d in deltas)
    ok_d = (not brk) and reason == "clean" and alive and finite
    print(f"    [probe] steps={tel['steps_completed']} base_loss={tel['base_loss']:.4f} "
          f"attached={tel['attached_loss']:.4f} delta_last={deltas[-1]:+.5f} "
          f"grad_rms_last={grads[-1]:.3e} step_time={tel['cost']['step_time']:.3f}s")
    print(f"    [probe] flags={reason} hard/quarantine={M.classify_broken(flags)}")
    print(f"(D) N=20 probe clean on rules    : {'PASS' if ok_d else 'FAIL'}")

    all_ok = ok_a and ok_b and ok_c and ok_d
    print(f"\nSIGMOID FIX ACCEPT: {'GREEN' if all_ok else 'RED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
