"""Apply the PRE-REGISTERED verdict rule to completed arm runs.

Reads results/<arm>/seed<k>/progress.json manifests. Primary comparison:
dynamic_exit vs continue_control SOFT-path val-loss DROP at matched tokens,
per paired sampler seed. Success requires sign-consistency across ALL seeds
AND content-varying gates. Pre-registered failure modes:
  - gates stayed shut (inert)            => PARK
  - gates open, no paired advantage      => "used but does not pay" => PARK
  - gates always-on (every sample max)   => "dynamic halting FAILED" even if
                                            the loss improved
Equal-token is primary; equal-wall-clock and the quality/compute Pareto
point (hard-path loss + measured overhead) are printed alongside.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
GATE_MIN = 0.01          # mean expected extra passes below this = inert
ALWAYS_ON_FRAC = 0.95    # hard 3-pass fraction above this = always-on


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
    dyn = _load("dynamic_exit")
    if not cc or not dyn:
        print("missing arm results; run continue_control and dynamic_exit first")
        sys.exit(1)
    seeds = sorted(set(cc) & set(dyn))
    print(f"paired seeds: {seeds}")

    horizon = min(m["history"][-1]["rel_tokens"]
                  for m in list(cc.values()) + list(dyn.values()))
    print(f"matched-token horizon: {horizon/1e6:.1f}M tokens\n")

    print(f"{'seed':>4s} {'cc drop':>9s} {'dyn drop':>9s} {'delta':>9s} "
          f"{'hard val':>9s} {'ovh%':>6s} {'E[extra]':>9s} {'3pass%':>7s}")
    deltas, expected_extras, three_pass_fracs = [], [], []
    for s in seeds:
        c0, d0 = cc[s]["history"][0], dyn[s]["history"][0]
        cN = _at_tokens(cc[s]["history"], horizon)
        dN = _at_tokens(dyn[s]["history"], horizon)
        assert cN and dN, f"seed {s}: no eval point at {horizon}"
        c_drop = c0["val_loss"] - cN["val_loss"]
        d_drop = d0["val_loss"] - dN["val_loss"]
        delta = d_drop - c_drop     # >0 == dynamic dropped MORE (better)
        deltas.append(delta)
        hm = dN.get("hard_metrics") or {}
        soft = dN.get("soft_stage_stats") or {}
        e_extra = sum(v.get("expected_extra_passes", 0.0)
                      for v in soft.values())
        expected_extras.append(e_extra)
        stage_stats = hm.get("hard_stage_stats", {})
        fr3 = [v.get("halt_after_pass_frac", [1, 0, 0])[2]
               for v in stage_stats.values()] or [0.0]
        three_pass_fracs.append(float(np.mean(fr3)))
        print(f"{s:>4d} {c_drop:>+9.4f} {d_drop:>+9.4f} {delta:>+9.4f} "
              f"{hm.get('hard_val_loss', float('nan')):>9.4f} "
              f"{hm.get('hard_block_overhead_frac', 0)*100:>5.1f} "
              f"{e_extra:>9.4f} {three_pass_fracs[-1]*100:>6.1f}")

    mean_d, lo, hi = _bootstrap(deltas)
    signs = "".join("+" if d > 0 else "-" for d in deltas)
    print(f"\npaired (dyn - cc) val-loss-drop delta: signs [{signs}] "
          f"mean {mean_d:+.4f} CI[{lo:+.4f},{hi:+.4f}]")

    print("\nequal-wall-clock (val loss at each arm's own eval wall times):")
    for s in seeds:
        for arm, m in (("cc", cc[s]), ("dyn", dyn[s])):
            tail = m["history"][-1]
            print(f"  seed {s} {arm}: {tail['wall_s']:.0f}s -> "
                  f"val {tail['val_loss']:.4f}")

    print("\nquality/compute Pareto point (end of horizon, per seed):")
    for s in seeds:
        dN = _at_tokens(dyn[s]["history"], horizon)
        hm = dN.get("hard_metrics") or {}
        print(f"  seed {s}: soft val {dN['val_loss']:.4f} | hard val "
              f"{hm.get('hard_val_loss', float('nan')):.4f} @ "
              f"+{hm.get('hard_block_overhead_frac', 0)*100:.1f}% blocks")
    for s in seeds:
        corr_p = RESULTS / "dynamic_exit" / f"seed{s}" / "summary.json"
        if corr_p.exists():
            corr = json.loads(corr_p.read_text()).get(
                "gate_difficulty_correlation")
            print(f"  seed {s} gate-vs-difficulty correlation: {corr}")

    cond_sign = all(d > 0 for d in deltas) and len(deltas) >= 2
    mean_extra = float(np.mean(expected_extras))
    cond_used = mean_extra >= GATE_MIN
    cond_always_on = float(np.mean(three_pass_fracs)) >= ALWAYS_ON_FRAC
    print("\n## Verdict (pre-registered)")
    print(f"  dyn beats continue_control, ALL seeds sign-consistent : {cond_sign}")
    print(f"  gates actually used (E[extra] {mean_extra:.4f} >= {GATE_MIN})  : {cond_used}")
    print(f"  gates always-on (3-pass frac >= {ALWAYS_ON_FRAC})            : {cond_always_on}")
    if cond_always_on:
        print("  => DYNAMIC HALTING FAILED (recurrence always maxed; not "
              "content-dependent) -- report as such even if the loss improved")
    elif cond_sign and cond_used:
        print("  => SUCCESS per protocol -> report to the user (scale/promotion "
              "decisions are THEIRS)")
    elif cond_used and not cond_sign:
        print("  => PARK: mechanism is USED but does not pay vs plain "
              "continued training (pre-registered negative)")
    else:
        print("  => PARK: gates stayed shut (inert) or inconsistent -- negative")


if __name__ == "__main__":
    main()
