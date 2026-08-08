"""POST-HOC control: is the 16-block dip a depth effect or a training-budget effect?

NOT pre-registered. The pre-registered run gave a non-monotone curve
(7 blocks 0.019 -> 13 blocks 0.065 -> 16 blocks 0.016, differenced), which the
protocol's decision rule calls INCONCLUSIVE and points at constraints 1 and 2
as first suspects. Constraint 2 is directly testable and cheap:

  scale_5  (13 blocks) final    = 64,628 steps  -> gain 0.0648
  scale_10 (16 blocks) only     =  3,934 steps  -> gain 0.0162

so the two points differ ~16x in training budget, not just in depth. scale_5
happens to have a checkpoint at 3,378 steps -- within 15% of scale_10's budget.
Running the same probe there gives a budget-MATCHED 13-block point.

Reading:
  * if the matched 13-block point drops to ~0.016, the 16-block dip is a
    training-maturity artefact, not evidence that depth stops helping;
  * if it stays high (~0.065), budget is not the explanation and the dip
    survives as a real (if confounded) observation.

Same probe module as the pre-registered run -- imported by path, not copied.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
SIBLING = (
    REPO_ROOT / "experiments" / "port_routing" / "2026-07-28-oracle-vs-search" / "code"
)
SURROGATE = (
    REPO_ROOT
    / "experiments"
    / "growth_surrogate"
    / "2026-07-06-probe-discrimination"
    / "code"
)
for _p in (str(REPO_ROOT), str(SURROGATE), str(SIBLING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent.parent / "results" / "budget_control.json"

# scale 5, 13 blocks, budget-matched to scale_10's 3,934 steps.
SCALE = 5
CKPT_REL = "runs/base/scale_5/checkpoints/ckpt_step_0000003378.pt"


def _load_sibling_probe():
    path = SIBLING / "oracle_probe.py"
    spec = importlib.util.spec_from_file_location("sibling_oracle_probe", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load sibling probe from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("GPU-mandatory")
    if OUT_PATH.exists() and OUT_PATH.stat().st_size > 0:
        raise SystemExit(f"refusing to overwrite existing results: {OUT_PATH}")

    probe = _load_sibling_probe()
    from base_loader import load_base
    from scale_planner import _base_spec_for
    from scale_profile import resolve_scale

    dev_memmap = np.memmap(REPO_ROOT / "data" / "dev.bin", dtype=np.uint16, mode="r")
    train_w, val_w, test_w = probe._sample_windows(dev_memmap)  # noqa: SLF001

    spec = _base_spec_for(resolve_scale(SCALE))
    net, _ = load_base(str(REPO_ROOT / CKPT_REL), spec=spec, device="cuda")
    n_blocks = int(net.n_layers)
    print(f"=== scale {SCALE} @ 3378 steps: {n_blocks} blocks, dim {spec.dim} ===",
          flush=True)

    caps = {
        "train": probe._capture_split(net, train_w, device="cuda"),  # noqa: SLF001
        "val": probe._capture_split(net, val_w, device="cuda"),      # noqa: SLF001
        "test": probe._capture_split(net, test_w, device="cuda"),    # noqa: SLF001
    }
    out: dict = {"post_hoc": True, "not_pre_registered": True, "scale": SCALE,
                 "n_blocks": n_blocks, "dim": int(spec.dim), "checkpoint": CKPT_REL,
                 "steps": 3378, "matched_against": "scale_10 @ 3934 steps",
                 "variants": {}}

    for variant in ("cumulative", "differenced"):
        res = probe._run_variant(  # noqa: SLF001
            windows_train=caps["train"], windows_val=caps["val"],
            windows_test=caps["test"], variant=variant,
            n_layers=n_blocks, device="cuda",
        )
        gains = {int(p): float(v["gain_vs_baseline_test"])
                 for p, v in res["per_port"].items()}
        base_ce = float(res["baseline"]["test_ce"])
        best = max(gains, key=gains.get)
        out["variants"][variant] = {
            "baseline_test_ce": base_ce, "per_port_gain": gains,
            "best_port": best, "best_gain": gains[best],
            "best_gain_frac_of_baseline": gains[best] / base_ce,
        }
        print(f"  {variant:12s} baseline CE {base_ce:.4f} | best port {best} "
              f"gain {gains[best]:+.5f} ({100 * gains[best] / base_ce:.3f}%)", flush=True)

    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
