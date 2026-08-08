"""GDN-lego acceptance -- GPU, the full campaign path for one new axis kind.

Validates the `gdn` (Gated DeltaNet, fla-backed) attention axis end-to-end as a
LEGO before any pool inclusion (pool inclusion is a separate, deliberate
GENERATOR_VERSION bump -- this script does NOT touch the generator):

  (A) axis contract on CUDA at the scale-1 dims: 3-D and 4-D forwards return
      the input rank/shape, outputs finite, gradients reach every parameter;
  (B) CAUSALITY: perturbing tokens >= t leaves outputs < t unchanged -- the
      wrapped fla kernel is a black box, so the next-token contract is proven
      empirically, not assumed;
  (C) dock_and_check on a FRESH scale-1 base per candidate (gdn depth 1 and 2):
      identity_pass, gate_delta under the CALIBRATED eps, commit parity and
      topology lock all hold;
  (D) a REAL N=20 CRN probe on the scale-1 base with the campaign batch plan:
      the calibrated objective rules flag NOTHING (clean), the island is alive
      (finite grad RMS every step), and the CRN delta series is finite.

Run from the repo root (reference/scale assets resolve relative to it).
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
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
from evolutionai.model.registry import AxisRegistry  # noqa: E402

THRESHOLDS = (Path(__file__).resolve().parents[1]
              / "results/scale_1/threshold_calibration_v2_N50.json")


def _gdn_candidate(depth: int) -> Candidate:
    name = f"gdn_d{depth}"
    layers = tuple(_layer("gdn", _pos_for("gdn")) for _ in range(depth))
    return Candidate(name, "reasonable",
                     LegoSpec(name=name, layers=layers, gate_type=GATE_PLASTIC))


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA yok -- bu accept GPU-zorunlu (proje kurali).")
        return 1
    device = "cuda"
    scale_profile = SPR.resolve_scale(1)
    _resolved, spec = scaled_spec(1)
    ckpt = resolve_base_ckpt(ADL._resolve_ckpt_dir(scale_profile, None))  # noqa: SLF001
    thr = ADL.resolve_thresholds(dry_run=False, thresholds_path=THRESHOLDS,
                                 scale_profile=scale_profile)

    # (A) axis contract at scale-1 dims ------------------------------------------------
    reg = AxisRegistry.default()
    axis = reg.build_attention("gdn", dim=spec.dim, n_heads=spec.n_heads,
                               head_dim=spec.head_dim, qk_norm=True).to(device)
    n_params = sum(p.numel() for p in axis.parameters())
    x3 = torch.randn(2, int(spec.seq_len), spec.dim, device=device)
    x4 = torch.randn(2, spec.n_heads, int(spec.seq_len), spec.head_dim, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o3 = axis(x3, None)
        o4 = axis(x4, None)
    o3.float().sum().backward()
    dead = [n for n, p in axis.named_parameters()
            if p.grad is None or not torch.isfinite(p.grad).all()]
    ok_a = (o3.shape == x3.shape and o4.shape == x4.shape
            and bool(torch.isfinite(o3).all()) and bool(torch.isfinite(o4).all())
            and not dead and axis.is_fast_path)
    print(f"(A) axis contract (3D/4D/grads)  : {'PASS' if ok_a else 'FAIL'}"
          f"  (params={n_params}, dead={dead[:3]})")

    # (B) causality ---------------------------------------------------------------------
    t_cut = int(spec.seq_len) // 2
    x3b = x3.clone()
    x3b[:, t_cut:] += 1.0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        o_ref = axis(x3, None)
        o_pert = axis(x3b, None)
    pre = float((o_ref[:, :t_cut] - o_pert[:, :t_cut]).abs().max())
    post = float((o_ref[:, t_cut:] - o_pert[:, t_cut:]).abs().max())
    ok_b = pre == 0.0 and post > 0.0
    print(f"(B) causality (no future leak)   : {'PASS' if ok_b else 'FAIL'}"
          f"  (pre-diff={pre:.3e}, post-diff={post:.3e})")

    # (C) dock on fresh scale-1 base ------------------------------------------------------
    ok_c = True
    for depth in (1, 2):
        cand = _gdn_candidate(depth)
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

    # (D) real N=20 CRN probe via the EXACT campaign path (_evaluate: fresh dock
    # for M3 signals + fresh base for the island-train probe) ----------------------------
    cand = _gdn_candidate(1)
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
    print(f"    [probe] flags={reason} hard/quarantine="
          f"{M.classify_broken(flags)}")
    print(f"(D) N=20 probe clean on rules    : {'PASS' if ok_d else 'FAIL'}")

    allok = ok_a and ok_b and ok_c and ok_d
    print(f"\nGDN LEGO ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
