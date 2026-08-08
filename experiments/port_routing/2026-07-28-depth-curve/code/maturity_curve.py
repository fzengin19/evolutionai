"""Does the reach-back ceiling keep growing with training, or does it saturate?

Follow-up to the budget control: the same probe on ALL 19 scale_5 checkpoints.
One model, one depth, one width -- the ONLY thing that varies is how long it
trained, so this is the clean version of the axis the depth curve stumbled on.

Same probe module as before, imported by path (not copied).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
SIBLING = REPO_ROOT / "experiments" / "port_routing" / "2026-07-28-oracle-vs-search" / "code"
SURROGATE = REPO_ROOT / "experiments" / "growth_surrogate" / "2026-07-06-probe-discrimination" / "code"
for _p in (str(REPO_ROOT), str(SURROGATE), str(SIBLING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent.parent / "results" / "maturity_curve.json"
SCALE = 5
CKPT_DIR = REPO_ROOT / "runs" / "base" / "scale_5" / "checkpoints"


def _probe():
    p = SIBLING / "oracle_probe.py"
    spec = importlib.util.spec_from_file_location("sibling_oracle_probe", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("GPU-mandatory")
    if OUT_PATH.exists() and OUT_PATH.stat().st_size > 0:
        raise SystemExit(f"refusing to overwrite: {OUT_PATH}")

    probe = _probe()
    from base_loader import load_base
    from scale_planner import _base_spec_for
    from scale_profile import resolve_scale

    dev = np.memmap(REPO_ROOT / "data" / "dev.bin", dtype=np.uint16, mode="r")
    tr, va, te = probe._sample_windows(dev)
    spec = _base_spec_for(resolve_scale(SCALE))

    ckpts = sorted(CKPT_DIR.glob("ckpt_step_*.pt"))
    out = {"scale": SCALE, "dim": int(spec.dim), "n_checkpoints": len(ckpts), "points": []}
    for ck in ckpts:
        step = int(re.search(r"ckpt_step_0*(\d+)\.pt", ck.name).group(1))
        net, _ = load_base(str(ck), spec=spec, device="cuda")
        caps = {k: probe._capture_split(net, w, device="cuda")
                for k, w in (("train", tr), ("val", va), ("test", te))}
        row = {"step": step, "n_blocks": int(net.n_layers), "variants": {}}
        for variant in ("cumulative", "differenced"):
            res = probe._run_variant(windows_train=caps["train"], windows_val=caps["val"],
                                     windows_test=caps["test"], variant=variant,
                                     n_layers=int(net.n_layers), device="cuda")
            gains = {int(p): float(v["gain_vs_baseline_test"]) for p, v in res["per_port"].items()}
            base_ce = float(res["baseline"]["test_ce"])
            best = max(gains, key=gains.get)
            row["variants"][variant] = {"baseline_test_ce": base_ce, "per_port_gain": gains,
                                        "best_port": best, "best_gain": gains[best],
                                        "best_gain_frac_of_baseline": gains[best] / base_ce}
        out["points"].append(row)
        d = row["variants"]["differenced"]
        print(f"step {step:>7}: baseline CE {d['baseline_test_ce']:.4f}  best port "
              f"{d['best_port']:>2}  gain {d['best_gain']:+.5f}  "
              f"({100*d['best_gain_frac_of_baseline']:.3f}%)", flush=True)
        del net, caps
        torch.cuda.empty_cache()

    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
