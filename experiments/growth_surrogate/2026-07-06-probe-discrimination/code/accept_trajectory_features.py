"""Trajectory-feature acceptance -- mostly PURE synthetic (feature math), plus one
real-probe check that attached_loss is EXACT (measured before the step loop).

  (A) real probe: tel carries base_loss + attached_loss + attached_loss_source==
      'exact_pre_step'; for a function-preserving reasonable candidate the initial
      jump is tiny (evidence it is the PRE-train attached value, not post-step-1);
  (B) early/late slope + acceleration on an accelerating-improvement series;
  (C) island_grad_alive_ratio counts finite/None correctly;
  (D) cost-normalized fields correct + null when a denominator is missing;
  (E) OLD sample (no attached_loss) -> approx_post_step_1, never 'exact';
  (F) shock + recovery: max_loss_spike, time_to_recover_attached.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import metrics as M  # noqa: E402
import reference_assets as RA  # noqa: E402
from base_loader import load_base, resolve_base_ckpt  # noqa: E402
from legos import reasonable_candidates  # noqa: E402
from probe import probe  # noqa: E402

CKPT_DIR = RA.resolve_reference_checkpoint().parent


def _close(a, b, eps=1e-6):
    return a is not None and b is not None and abs(a - b) <= eps


def main() -> int:
    # (A) real probe -> EXACT attached_loss, produced before any train step
    ckpt = resolve_base_ckpt(CKPT_DIR)
    reasonable = next(c for c in reasonable_candidates() if c.name == "softmax_d1")
    net, _ = load_base(ckpt)
    tel = probe(reasonable, net, n_steps=2, batch_size=4, crn_seed=0)
    has_exact = (tel.get("attached_loss") is not None
                 and tel.get("attached_loss_source") == "exact_pre_step"
                 and tel.get("base_loss") is not None)
    feats = M.all_features(tel)
    # function-preserving dock (gate 1e-4) -> attached ~= base -> tiny jump; this is
    # the evidence attached_loss is the PRE-train value (post-step-1 could drift).
    jump_pct = feats.get("initial_loss_jump_pct")
    ok_a = (has_exact and jump_pct is not None and abs(jump_pct) < 0.05
            and "loss_improvement_per_mparam" in feats)
    print(f"  attached_loss={tel.get('attached_loss')} source={tel.get('attached_loss_source')} "
          f"base_loss={tel.get('base_loss')} jump_pct={jump_pct}")
    print(f"(A) real probe -> EXACT attached_loss pre-step : {'PASS' if ok_a else 'FAIL'}")

    # (B) early/late slope + acceleration (accelerating improvement)
    b = M.trajectory_features({"crn_grown_loss_series": [3.30, 3.28, 3.24, 3.18, 3.10, 3.00],
                               "base_loss": 3.30})
    ok_b = (b["early_slope"] < 0 and b["late_slope"] < 0
            and b["late_slope"] < b["early_slope"]           # improvement accelerating
            and b["improvement_acceleration"] > 0
            and _close(b["loss_slope_acceleration"], b["late_slope"] - b["early_slope"]))
    print(f"  early={b['early_slope']:.4f} late={b['late_slope']:.4f} "
          f"impr_accel={b['improvement_acceleration']:.4f}")
    print(f"(B) early/late slope + acceleration            : {'PASS' if ok_b else 'FAIL'}")

    # (C) island_grad_alive_ratio
    r_half = M.trajectory_features({"island_grad_rms_series": [1e-4, None, 1e-4, None]})
    r_zero = M.trajectory_features({"island_grad_rms_series": [None, None, None]})
    r_full = M.trajectory_features({"island_grad_rms_series": [1e-4, 2e-4]})
    ok_c = (_close(r_half["island_grad_alive_ratio"], 0.5)
            and _close(r_zero["island_grad_alive_ratio"], 0.0)
            and _close(r_full["island_grad_alive_ratio"], 1.0))
    print(f"(C) island_grad_alive_ratio (0.5/0.0/1.0)      : {'PASS' if ok_c else 'FAIL'}"
          f"  ({r_half['island_grad_alive_ratio']}/{r_zero['island_grad_alive_ratio']}/"
          f"{r_full['island_grad_alive_ratio']})")

    # (D) cost-normalized + null on missing denominator
    d_tel = {"base_loss": 3.30, "crn_grown_loss_series": [3.20, 3.10, 3.00],
             "cost": {"trainable_param_count": 2_000_000, "step_time": 0.5,
                      "peak_vram": None, "optimizer_state_bytes": 4_000_000}}
    d = M.all_features(d_tel)   # improvement = 3.30 - 3.00 = 0.30
    ok_d = (_close(d["loss_improvement_per_mparam"], 0.15)     # 0.30 / 2.0 Mparam
            and _close(d["loss_improvement_per_second"], 0.60)  # 0.30 / 0.5 s
            and d["loss_improvement_per_gb_vram"] is None       # vram None -> null
            and _close(d["loss_improvement_per_optimizer_mb"], 0.075))  # 0.30 / 4.0 MB
    print(f"(D) cost-normalized fields + null denom        : {'PASS' if ok_d else 'FAIL'}"
          f"  (per_mparam={d['loss_improvement_per_mparam']}, "
          f"per_gb_vram={d['loss_improvement_per_gb_vram']})")

    # (E) OLD partial sample (no attached_loss) -> approx, never exact
    e = M.trajectory_features({"crn_grown_loss_series": [3.25, 3.20], "base_loss": 3.30})
    ok_e = (e["attached_loss_source"] == "approx_post_step_1"
            and _close(e["attached_loss"], 3.25))
    print(f"(E) old sample fallback -> approx (not exact)  : {'PASS' if ok_e else 'FAIL'}"
          f"  (source={e['attached_loss_source']})")

    # (F) shock + recovery
    f = M.trajectory_features({"crn_grown_loss_series": [3.50, 3.45, 3.30, 3.20],
                               "base_loss": 3.30, "attached_loss": 3.35,
                               "attached_loss_source": "exact_pre_step"})
    ok_f = (_close(f["max_loss_spike"], 0.20)                  # 3.50 - 3.30
            and f["time_to_recover_attached"] == 2)            # first <= 3.35 at idx 2
    print(f"(F) max_loss_spike + time_to_recover_attached  : {'PASS' if ok_f else 'FAIL'}"
          f"  (spike={f['max_loss_spike']:.2f}, ttr={f['time_to_recover_attached']})")

    allok = ok_a and ok_b and ok_c and ok_d and ok_e and ok_f
    print(f"\nTRAJECTORY FEATURES ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
