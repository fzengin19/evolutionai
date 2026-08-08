"""Apply the PRE-REGISTERED verdict rule to completed arm runs.

Reads results/<arm>/seed<k>/progress.json manifests. Primary comparison:
bp_adaptive_t4 vs continue_control val-loss DROP at matched tokens, per paired
sampler seed. Success requires sign-consistency across ALL seeds; "loss went
down" alone is NOT success; gates open with ~0 delta => used-but-does-not-pay
=> PARK. Equal-token is primary; equal-wall-clock curves printed separately.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
KNOB_MIN = 0.01


def _load(arm: str) -> dict[int, dict]:
    out = {}
    for p in sorted(RESULTS.glob(f"{arm}/seed*/progress.json")):
        m = json.loads(p.read_text())
        out[int(m["seed_idx"])] = m
    return out


def _at_tokens(hist: list, tokens: int) -> dict | None:
    exact = [h for h in hist if h["rel_tokens"] == tokens]
    return exact[0] if exact else None


def _bootstrap(deltas: list[float], n: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    d = np.asarray(deltas, dtype=np.float64)
    means = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))


def main() -> None:
    cc = _load("continue_control")
    bp = _load("bp_adaptive_t4")
    if not cc or not bp:
        print("missing arm results; run continue_control and bp_adaptive_t4 first")
        sys.exit(1)
    seeds = sorted(set(cc) & set(bp))
    print(f"paired seeds: {seeds}")

    horizon = min(m["history"][-1]["rel_tokens"]
                  for m in list(cc.values()) + list(bp.values()))
    print(f"matched-token horizon: {horizon/1e6:.1f}M tokens\n")

    print(f"{'seed':>4s} {'cc drop':>9s} {'bp drop':>9s} {'delta':>9s} "
          f"{'cc hard':>9s} {'bp hard':>9s} {'gate mean':>9s}")
    deltas, hard_deltas, knobs = [], [], []
    for s in seeds:
        c0, b0 = cc[s]["history"][0], bp[s]["history"][0]
        cN = _at_tokens(cc[s]["history"], horizon)
        bN = _at_tokens(bp[s]["history"], horizon)
        assert cN and bN, f"seed {s}: no eval point at {horizon}"
        c_drop = c0["val_loss"] - cN["val_loss"]
        b_drop = b0["val_loss"] - bN["val_loss"]
        d = b_drop - c_drop        # >0 == bp dropped MORE (bp better)
        gl = bN.get("gate_layers") or {}
        knob = float(np.mean([v["gate_mean"] for v in gl.values()])) if gl else 0.0
        deltas.append(d)
        hard_deltas.append(cN["hard_val_loss"] - bN["hard_val_loss"])
        knobs.append(knob)
        print(f"{s:>4d} {c_drop:>+9.4f} {b_drop:>+9.4f} {d:>+9.4f} "
              f"{cN['hard_val_loss']:>9.4f} {bN['hard_val_loss']:>9.4f} "
              f"{knob:>9.4f}")

    mean_d, lo, hi = _bootstrap(deltas)
    signs = "".join("+" if d > 0 else "-" for d in deltas)
    print(f"\npaired (bp - cc) val-loss-drop delta: signs [{signs}] "
          f"mean {mean_d:+.4f} CI[{lo:+.4f},{hi:+.4f}]")
    mh, hl, hh = _bootstrap(hard_deltas)
    print(f"hard-subset delta (cc - bp end loss):  mean {mh:+.4f} "
          f"CI[{hl:+.4f},{hh:+.4f}]")

    print("\nequal-wall-clock (val loss at each arm's own eval wall times):")
    for s in seeds:
        for arm, m in (("cc", cc[s]), ("bp", bp[s])):
            tail = m["history"][-1]
            print(f"  seed {s} {arm}: {tail['wall_s']:.0f}s -> "
                  f"val {tail['val_loss']:.4f}")

    cond_sign = all(d > 0 for d in deltas) and len(deltas) >= 2
    knob_mean = float(np.mean(knobs))
    cond_knob = knob_mean >= KNOB_MIN
    print(f"\n## Verdict (pre-registered)")
    print(f"  bp beats continue_control, ALL seeds sign-consistent : {cond_sign}")
    print(f"  gates actually opened (mean {knob_mean:.4f} >= {KNOB_MIN}) : {cond_knob}")
    if cond_sign and cond_knob:
        print("  => SUCCESS per protocol -> report to the user (width_control "
              "run + scale decision are THEIRS)")
    elif cond_knob and not cond_sign:
        print("  => PARK: mechanism is USED but does not pay vs plain "
              "continued training (pre-registered negative)")
    else:
        print("  => PARK: gates stayed shut (inert) or inconsistent -- negative")


if __name__ == "__main__":
    main()
