"""M5 acceptance -- CPU, no training step.

Proves the deterministic objective-broken rules fire on the RIGHT failure type
and spare the reasonable candidates, and that the module is pure-lane:
  (A) purity -- metrics.py imports no evolutionai;
  (B) REAL M3 data (dock on the live base): reasonable -> clean; non_fp_init ->
      gate_delta_fail; construct_fail -> construct_fail;
  (C) SYNTHETIC M4-shaped train-time telemetry: dead_island -> dead_gradient;
      divergent -> diverge (both value-rise and NaN); healthy -> clean;
  (D) features() returns the soft signals (robust slope band, etc.).
"""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import metrics as M  # noqa: E402
from base_loader import load_base, resolve_base_ckpt  # noqa: E402
from inject import dock_and_check  # noqa: E402
from legos import control_candidates, reasonable_candidates  # noqa: E402
import reference_assets as RA  # noqa: E402

CKPT_DIR = RA.resolve_reference_checkpoint().parent
THR = M.RuleThresholds()


def _tel_from_dock(r) -> dict:
    return {"construct_error": r.construct_error, "identity_pass": r.identity_pass,
            "gate_delta": r.gate_delta}


def main() -> int:
    ckpt = resolve_base_ckpt(CKPT_DIR)

    # (A) purity: metrics.py must not import evolutionai.
    src = (Path(__file__).parent / "metrics.py").read_text()
    ok_pure = ("import evolutionai" not in src) and ("from evolutionai" not in src)
    print(f"(A) pure lane (no evolutionai)  : {'PASS' if ok_pure else 'FAIL'}")

    # (B) REAL M3 data
    reasonable = next(c for c in reasonable_candidates() if c.name == "softmax_d1")
    ctrls = {c.pathology: c for c in control_candidates()}
    real = {}
    for label, cand in [("reasonable", reasonable),
                        ("non_fp_init", ctrls["non_fp_init"]),
                        ("construct_fail", ctrls["construct_fail"])]:
        net, _ = load_base(ckpt)
        r = dock_and_check(cand, net)
        brk, flags, reason = M.objective_broken(_tel_from_dock(r), THR)
        real[label] = (brk, reason)
        print(f"    [real] {label:<15} broken={brk} reason={reason}")
    ok_b = (real["reasonable"] == (False, "clean")
            and real["non_fp_init"][1] == "gate_delta_fail"
            and real["construct_fail"][1] == "construct_fail")
    print(f"(B) real M3 -> right flags       : {'PASS' if ok_b else 'FAIL'}")

    # (C) SYNTHETIC M4-shaped train-time telemetry
    healthy_base = [3.30, 3.29, 3.28, 3.27]
    syn = {
        "dead_island": {"identity_pass": True, "gate_delta": 0.0,
                        "crn_base_loss_series": healthy_base,
                        "crn_grown_loss_series": healthy_base,
                        "island_grad_rms_series": [0.0, 0.0, 0.0, 0.0],
                        "base_grad_rms": 1e-4},
        "divergent_rise": {"identity_pass": True, "gate_delta": 0.0,
                           "crn_base_loss_series": healthy_base,
                           "crn_grown_loss_series": [3.30, 3.6, 4.1, 4.8],
                           "island_grad_rms_series": [1e-4, 1e-4, 1e-4, 1e-4],
                           "base_grad_rms": 1e-4},
        "divergent_nan": {"identity_pass": True, "gate_delta": 0.0,
                          "crn_base_loss_series": healthy_base,
                          "crn_grown_loss_series": [3.30, float("nan"), 4.1, 4.8],
                          "island_grad_rms_series": [1e-4] * 4, "base_grad_rms": 1e-4},
        "healthy": {"identity_pass": True, "gate_delta": 0.0,
                    "crn_base_loss_series": healthy_base,
                    "crn_grown_loss_series": [3.30, 3.285, 3.27, 3.255],
                    "island_grad_rms_series": [1e-4] * 4, "base_grad_rms": 1e-4},
    }
    # divergent_rise ends 1.53 above base (sustained diverge, HARD) and also
    # spiked past spike_bound on the way (loss_spike, quarantine label) -- the
    # two loss-excess definitions are separate flags since the council split.
    exp = {"dead_island": "dead_gradient", "divergent_rise": "diverge+loss_spike",
           "divergent_nan": "diverge", "healthy": "clean"}
    ok_c = True
    for label, tel in syn.items():
        brk, flags, reason = M.objective_broken(tel, THR)
        good = reason == exp[label] and (brk == (label != "healthy"))
        ok_c = ok_c and good
        print(f"    [syn]  {label:<15} broken={brk} reason={reason}  ({'ok' if good else 'BAD'})")
    print(f"(C) synthetic train-time flags   : {'PASS' if ok_c else 'FAIL'}")

    # (D) features
    feats = M.features(syn["healthy"])
    ok_d = (feats["robust_slope"]["slope"] is not None
            and feats["robust_slope"]["ci_low"] is not None
            and feats["gate_delta"] == 0.0)
    print(f"(D) features() soft signals      : {'PASS' if ok_d else 'FAIL'}"
          f"  (slope={feats['robust_slope']['slope']:.2e})")

    # (E) threshold calibration: the 3 SEPARABLE reject thresholds are derived
    # from control-vs-reasonable telemetry (each lands in the gap); the 2
    # UNCALIBRATED ones stay at base defaults; overlap / missing-axis raises.
    healthy_isl = [1e-4] * 4
    reasonable_tel = [{"gate_delta": 1e-4, "crn_base_loss_series": healthy_base,
                       "crn_grown_loss_series": [3.30, 3.285, 3.27, 3.255],
                       "island_grad_rms_series": healthy_isl}]
    control_tel = [
        {"gate_delta": 0.5, "crn_base_loss_series": healthy_base,       # non_fp_init
         "crn_grown_loss_series": healthy_base, "island_grad_rms_series": healthy_isl},
        {"gate_delta": 0.0, "crn_base_loss_series": healthy_base,       # divergent (spike)
         "crn_grown_loss_series": [3.30, 18.5, 3.30, 3.30], "island_grad_rms_series": healthy_isl},
        {"gate_delta": 0.0, "crn_base_loss_series": healthy_base,       # dead_island
         "crn_grown_loss_series": healthy_base, "island_grad_rms_series": [0.0, 0.0, 0.0, 0.0]},
    ]
    base = M.RuleThresholds()
    cal = M.calibrate_thresholds(control_tel, reasonable_tel, version="phase1b-test")
    sep_gate = 1e-4 < cal.gate_delta_eps < 0.5
    sep_spike = (18.5 - 3.30) > cal.spike_bound > 0.0
    sep_dead = 0.0 <= cal.dead_grad_floor < 1e-4
    kept = (cal.diverge_margin == base.diverge_margin
            and cal.slope_min_effect == base.slope_min_effect)
    # overlap on the dead-grad axis -> raise (under-discrimination is a finding)
    overlap_raises = False
    try:
        M.calibrate_thresholds(
            [{"island_grad_rms_series": [1e-4], "gate_delta": 0.5,
              "crn_grown_loss_series": [3.3, 18.5], "crn_base_loss_series": [3.3, 3.3]}],
            [{"island_grad_rms_series": [1e-5], "gate_delta": 1e-4,
              "crn_grown_loss_series": [3.3, 3.3], "crn_base_loss_series": [3.3, 3.3]}],
            version="x")
    except ValueError:
        overlap_raises = True
    ok_e = sep_gate and sep_spike and sep_dead and kept and overlap_raises
    print(f"    calibrated: gate_delta_eps={cal.gate_delta_eps:.3e} "
          f"spike_bound={cal.spike_bound:.3f} dead_grad_floor={cal.dead_grad_floor:.3e} "
          f"(ver={cal.version})")
    print(f"    uncalibrated kept at base: diverge_margin={cal.diverge_margin} "
          f"slope_min_effect={cal.slope_min_effect}")
    print(f"(E) threshold calibration        : {'PASS' if ok_e else 'FAIL'}"
          f"  (gap gate/spike/dead={sep_gate}/{sep_spike}/{sep_dead} kept={kept} "
          f"overlap_raises={overlap_raises})")

    allok = ok_pure and ok_b and ok_c and ok_d and ok_e
    print(f"\nM5 ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
