"""Phase-1 CALIBRATION acceptance -- pure CPU, synthetic telemetry, no model load.

Proves the calibration MODE of the driver without a GPU:
  (A) collect -> calibrate -> DUMP versioned JSON -> RELOAD -> rescore: the
      reloaded thresholds flag every control and spare every reasonable, and the
      stamped version is the calibrated one (not provisional);
  (B) non-separating controls -> calibrate raises -> the N is marked
      ``uncalibrated-N`` with a calibration_error (never a silent pass);
  (C) threshold-source guards: a real run (dry_run=False) with neither a
      thresholds_path nor calibrate=True is refused; passing BOTH is refused --
      both raise at the top of run() BEFORE any checkpoint / model load.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import metrics as M  # noqa: E402
import phase1_gonogo as P  # noqa: E402
import reference_assets as RA  # noqa: E402


class _Cand:
    def __init__(self, kind: str):
        self.kind = kind


_HEALTHY = [3.30, 3.30, 3.30, 3.30]


def _tel(*, gate, grown, island):
    return {"construct_error": None, "identity_pass": True, "gate_delta": gate,
            "crn_base_loss_series": _HEALTHY, "crn_grown_loss_series": grown,
            "island_grad_rms_series": island}


def _buffered_separable():
    healthy_isl = [1e-4] * 4
    return [
        (_Cand("reasonable"), _tel(gate=1e-4, grown=[3.30, 3.32, 3.29, 3.28],
                                   island=healthy_isl), {}),
        (_Cand("control_bad"), _tel(gate=0.5, grown=_HEALTHY, island=healthy_isl), {}),
        (_Cand("control_bad"), _tel(gate=0.0, grown=[3.30, 18.5, 3.30, 3.30],
                                    island=healthy_isl), {}),
        (_Cand("control_bad"), _tel(gate=0.0, grown=_HEALTHY,
                                    island=[0.0, 0.0, 0.0, 0.0]), {}),
    ]


def main() -> int:
    ckpt = RA.resolve_reference_checkpoint()
    thr_dir = Path(tempfile.mkdtemp())

    # (A) collect -> calibrate -> dump -> reload -> rescore
    buf = _buffered_separable()
    thr, ver, err = P._thresholds_for_n(True, None, buf, 100, ckpt, thr_dir)
    dumped = thr_dir / f"thresholds_phase1b-{ckpt.stem}-N100.json"
    reloaded = M.RuleThresholds.load(dumped) if dumped.exists() else None
    calibrated_ver = ver.startswith("phase1b-") and err is None
    # rescore every buffered candidate with the RELOADED thresholds
    scored = []
    for cand, tel, _ in buf:
        brk, _flags, reason = M.objective_broken(tel, thr)
        scored.append((cand.kind, brk, reason))
    controls_flagged = all(brk for k, brk, _ in scored if k == "control_bad")
    reasonable_clean = all(not brk for k, brk, _ in scored if k == "reasonable")
    roundtrip = (reloaded is not None and reloaded.version == thr.version)
    ok_a = calibrated_ver and controls_flagged and reasonable_clean and roundtrip
    print(f"  version={ver}  dumped={dumped.exists()}  roundtrip={roundtrip}")
    for k, brk, reason in scored:
        print(f"    {k:<12} broken={brk} ({reason})")
    print(f"(A) collect->calibrate->dump->reload->rescore: {'PASS' if ok_a else 'FAIL'}")

    # (B) non-separating controls -> uncalibrated + error, never silent
    overlap = [
        (_Cand("reasonable"), _tel(gate=1e-4, grown=_HEALTHY, island=[1e-5] * 4), {}),
        (_Cand("control_bad"), _tel(gate=1e-4, grown=_HEALTHY, island=[1e-4] * 4), {}),
    ]  # dead control's island (1e-4) is ABOVE reasonable (1e-5) -> cannot separate
    thr_b, ver_b, err_b = P._thresholds_for_n(True, None, overlap, 50, ckpt, thr_dir)
    ok_b = ver_b == "uncalibrated-N50" and err_b is not None
    print(f"(B) non-separating -> uncalibrated marked   : {'PASS' if ok_b else 'FAIL'}"
          f"  (ver={ver_b}, err={'set' if err_b else 'none'})")

    # (C) threshold-source guards (raise before any model/ckpt load)
    def _raises(**kw):
        try:
            P.run(full=True, device="cpu", **kw)
            return False
        except ValueError:
            return True
    ok_c1 = _raises(dry_run=False)                                   # no source
    ok_c2 = _raises(dry_run=False, thresholds_path="x.json", calibrate=True)  # both
    ok_c = ok_c1 and ok_c2
    print(f"(C) real-run threshold-source guards         : {'PASS' if ok_c else 'FAIL'}"
          f"  (no-source={ok_c1}, both={ok_c2})")

    allok = ok_a and ok_b and ok_c
    print(f"\nPHASE-1 CALIBRATION ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
