"""M1 acceptance -- run offline on CPU (never touches the GPU / live loop).

Proves the base snapshot loads COMPLETELY and DETERMINISTICALLY:
  (A) fixed-val of the loaded base is in the trained band (~3.26), not the
      ~ln(vocab) a random/incomplete load would give -> complete weights;
  (B) two independent loads give byte-identical fixed-val -> deterministic;
  (C) reports the loaded val next to the run's nearest recorded val.

Usage: run with CUDA_VISIBLE_DEVICES="" from the repo root.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

for _p in (str(Path(__file__).resolve().parents[4]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from base_loader import eval_fixed_val, load_base, resolve_base_ckpt  # noqa: E402
import reference_assets as RA  # noqa: E402

CKPT_DIR = RA.resolve_reference_checkpoint().parent
TELEMETRY = CKPT_DIR.parent / "telemetry.jsonl"


def _nearest_recorded_val(step: int) -> tuple[int, float] | None:
    best = None
    with TELEMETRY.open() as fh:
        for line in fh:
            if '"val"' not in line:
                continue
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("event") != "val":
                continue
            d = abs(int(e["step"]) - step)
            if best is None or d < best[0]:
                best = (d, int(e["step"]), float(e["val_loss"]))
    return (best[1], best[2]) if best else None


def main() -> int:
    try:
        ckpt = resolve_base_ckpt(CKPT_DIR)
    except FileNotFoundError as exc:
        print(f"accept_m1: {exc}", file=sys.stderr)
        return 2
    net1, extra1 = load_base(ckpt)
    try:
        step = int(ckpt.stem.rsplit("_", 1)[-1])
    except ValueError:
        step = int(extra1.get("step", 0))
    # Token count from the checkpoint's OWN extra (not a hardcoded batch plan):
    # if the batch plan ever changes, this stays correct.
    tok = extra1.get("consumed_tokens")
    tok_str = f"~{tok/1e9:.2f}B tok" if isinstance(tok, (int, float)) else "tok=?"
    print(f"# checkpoint: {ckpt.name}  (step {step}, {tok_str})")
    v1 = eval_fixed_val(net1, extra1)
    net2, extra2 = load_base(ckpt)
    v2 = eval_fixed_val(net2, extra2)

    rec = _nearest_recorded_val(step)
    print(f"# loaded fixed-val (load 1): {v1:.4f}")
    print(f"# loaded fixed-val (load 2): {v2:.4f}")
    if rec:
        print(f"# nearest recorded val: {rec[1]:.4f} @ step {rec[0]}")

    ok_band = 2.5 < v1 < 4.0            # trained band, not ~10.2 (random/incomplete)
    ok_det = abs(v1 - v2) < 1e-9        # deterministic complete load
    ok_rec = rec is not None and abs(v1 - rec[1]) < 0.02  # matches the run
    print(f"\n(A) trained band 2.5<v<4.0 : {'PASS' if ok_band else 'FAIL'}  ({v1:.4f})")
    print(f"(B) deterministic (v1==v2) : {'PASS' if ok_det else 'FAIL'}  (|d|={abs(v1-v2):.2e})")
    print(f"(C) matches recorded (<0.02): {'PASS' if ok_rec else 'FAIL'}"
          + (f"  (|d|={abs(v1-rec[1]):.4f})" if rec else "  (no recorded val)"))
    allok = ok_band and ok_det and ok_rec
    print(f"\nM1 ACCEPTANCE: {'GREEN' if allok else 'RED'}")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
