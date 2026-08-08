"""Does the reach-back ceiling grow with scale? Runs the sibling probe on 3 bases.

The sibling experiment (../../2026-07-28-oracle-vs-search) measured, on a
7-block base, how much a linear readout gains from an earlier port beyond the
state a docked lego already receives. Best port: +0.019 CE. This script repeats
that measurement at 7 / 13 / 16 blocks and reports whether the ceiling rises.

The probe itself is NOT reimplemented -- the sibling module is loaded by file
path (its directory name has dashes, so it is not importable as a package) and
its functions are called with a different network. Reimplementing it would let
the two experiments silently drift apart.

Nothing under evolutionai/ is touched: the bases are loaded through the same
experiment-lane seam the sibling uses (scale_profile + scale_planner +
base_loader from the growth_surrogate lane).

Run from the repo root with the mamba venv.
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

OUT_PATH = Path(__file__).resolve().parent.parent / "results" / "depth_curve.json"

# (scale, n_blocks, checkpoint) -- all three verified loadable on 2026-07-28.
LADDER = [
    (1, 7, "runs/base/scale_1/checkpoints/ckpt_step_0000007914.pt"),
    (5, 13, "runs/base/scale_5/checkpoints/ckpt_step_0000064628.pt"),
    (10, 16, "runs/base/main/checkpoints/ckpt_step_0000003934.pt"),
]


def _load_sibling_probe():
    """Import the sibling oracle_probe module by path (dashed directory)."""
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
        raise SystemExit("GPU-mandatory: this probe needs CUDA")
    if OUT_PATH.exists() and OUT_PATH.stat().st_size > 0:
        raise SystemExit(f"refusing to overwrite existing results: {OUT_PATH}")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    probe = _load_sibling_probe()
    from base_loader import load_base
    from scale_planner import _base_spec_for
    from scale_profile import resolve_scale

    dev_memmap = np.memmap(REPO_ROOT / "data" / "dev.bin", dtype=np.uint16, mode="r")
    train_w, val_w, test_w = probe._sample_windows(dev_memmap)  # noqa: SLF001

    out: dict = {"ladder": [], "seq_len": probe.SEQ_LEN,
                 "windows_per_split": probe.WINDOWS_PER_SPLIT,
                 "note": "probe code imported from the sibling experiment, not copied"}

    for scale, n_blocks_expected, ckpt_rel in LADDER:
        ckpt = REPO_ROOT / ckpt_rel
        spec = _base_spec_for(resolve_scale(scale))
        net, _ = load_base(str(ckpt), spec=spec, device="cuda")
        n_blocks = int(net.n_layers)
        if n_blocks != n_blocks_expected:
            raise RuntimeError(
                f"scale {scale}: expected {n_blocks_expected} blocks, loaded {n_blocks}"
            )
        print(f"\n=== scale {scale}: {n_blocks} blocks, dim {spec.dim} ===", flush=True)

        caps = {
            "train": probe._capture_split(net, train_w, device="cuda"),  # noqa: SLF001
            "val": probe._capture_split(net, val_w, device="cuda"),      # noqa: SLF001
            "test": probe._capture_split(net, test_w, device="cuda"),    # noqa: SLF001
        }
        entry: dict = {"scale": scale, "n_blocks": n_blocks, "dim": int(spec.dim),
                       "checkpoint": ckpt_rel, "variants": {}}

        for variant in ("cumulative", "differenced"):
            res = probe._run_variant(  # noqa: SLF001
                windows_train=caps["train"],
                windows_val=caps["val"],
                windows_test=caps["test"],
                variant=variant,
                n_layers=n_blocks,
                device="cuda",
            )
            gains = {int(p): float(v["gain_vs_baseline_test"])
                     for p, v in res["per_port"].items()}
            base_ce = float(res["baseline"]["test_ce"])
            best_port = max(gains, key=gains.get)
            entry["variants"][variant] = {
                "baseline_test_ce": base_ce,
                "per_port_gain": gains,
                "best_port": best_port,
                "best_gain": gains[best_port],
                # protocol constraint 4: models have different baseline CE, so
                # report the gain as a fraction of it as well
                "best_gain_frac_of_baseline": gains[best_port] / base_ce,
            }
            print(f"  {variant:12s} baseline CE {base_ce:.4f} | best port "
                  f"{best_port} gain {gains[best_port]:+.5f} "
                  f"({100 * gains[best_port] / base_ce:.3f}% of baseline)", flush=True)

        out["ladder"].append(entry)
        del net, caps
        torch.cuda.empty_cache()

    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT_PATH}")

    print("\n=== DEPTH CURVE (best-port gain) ===")
    print(f"{'blocks':>7} {'dim':>5} {'cum abs':>10} {'cum %':>8} {'diff abs':>10} {'diff %':>8}")
    for e in out["ladder"]:
        c = e["variants"]["cumulative"]
        d = e["variants"]["differenced"]
        print(f"{e['n_blocks']:>7} {e['dim']:>5} {c['best_gain']:>10.5f} "
              f"{100 * c['best_gain_frac_of_baseline']:>7.3f}% {d['best_gain']:>10.5f} "
              f"{100 * d['best_gain_frac_of_baseline']:>7.3f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
