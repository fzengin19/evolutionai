"""Read real_corpus_lm.json and apply the PRE-REGISTERED verdict rule.

Primary readout at n=5: per-seed delta sign consistency vs the matched control on
final_val_loss and late_slope (lower is better -> a mechanism win is a NEGATIVE raw
delta, i.e. a POSITIVE signed delta after the lower-is-better sign flip). The bootstrap
CI is reported but is not the sole arbiter at this n. A mechanism promotes only if it
improves final val loss OR late slope with sign consistency across ALL seeds and
acceptable speed/VRAM; otherwise it is PARKED as a negative result.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _fmt(x, p=4):
    return "nan" if x is None or x != x else f"{x:.{p}f}"


def main(path):
    d = json.load(open(path))
    cfg, pa, raw = d["config"], d["per_arm"], d["raw"]
    ctrl_of = d["control_of"]
    arms = list(pa.keys())
    sm = pa["softmax"]
    print(f"# real_corpus_lm  ({cfg['dim']}d x{cfg['n_blocks']}L, seq{cfg['seq_len']}, "
          f"{cfg['tokens_seen']:,} tokens/arm, seeds {d['seeds']})\n")

    hdr = f"{'arm':18s} {'params':>10s} {'final_val':>10s} {'drop':>8s} " \
          f"{'late_slope':>11s} {'tok/s':>8s} {'vram_MB':>8s} {'nan':>4s} {'knob':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for a in arms:
        m = pa[a]
        knob = m["knob"]["mean"] if m["knob"]["n"] else None
        print(f"{a:18s} {int(m['params_total']['mean']):>10,} "
              f"{_fmt(m['final_val_loss']['mean']):>10s} "
              f"{_fmt(m['val_loss_drop']['mean']):>8s} "
              f"{_fmt(m['late_slope']['mean'],2):>11s} "
              f"{int(m['tokens_per_sec']['mean']):>8,} "
              f"{int(m['peak_vram_mb']['mean']):>8,} "
              f"{int(m['nan_inf_count']['mean']):>4d} "
              f"{_fmt(knob):>7s}")

    print("\n## Per-seed delta signs vs matched control (win = final val loss LOWER)\n")
    verdicts = {}
    for a in arms:
        ctrl = ctrl_of.get(a)
        if not ctrl:
            continue
        av = [r["final_val_loss"] for r in raw[a]]
        cv = [r["final_val_loss"] for r in raw[ctrl]]
        la = [r["late_slope"] for r in raw[a]]
        lc = [r["late_slope"] for r in raw[ctrl]]
        d_val = [c - x for x, c in zip(av, cv)]   # >0 == arm better (lower loss)
        d_slp = [c - x for x, c in zip(la, lc)]   # >0 == arm steeper descent
        signs_val = "".join("+" if v > 0 else "-" if v < 0 else "0" for v in d_val)
        signs_slp = "".join("+" if v > 0 else "-" if v < 0 else "0" for v in d_slp)
        all_better_val = all(v > 0 for v in d_val) and len(d_val) >= 2
        all_better_slp = all(v > 0 for v in d_slp) and len(d_slp) >= 2
        pv = d["paired_vs_control"][a]["final_val_loss"]
        # speed/vram acceptability vs softmax
        tps_ratio = pa[a]["tokens_per_sec"]["mean"] / sm["tokens_per_sec"]["mean"]
        vram_ratio = pa[a]["peak_vram_mb"]["mean"] / sm["peak_vram_mb"]["mean"]
        acceptable = tps_ratio > 0.5 and vram_ratio < 2.0 and pa[a]["nan_inf_count"]["mean"] == 0
        # Automated gate keys on the PRIMARY metric (final val loss) sign-consistency;
        # late-slope-only wins are flagged for human judgment (protocol allows "OR
        # slope"), not auto-promoted, since late_slope is the noisier metric.
        promote = all_better_val and acceptable
        slope_only = all_better_slp and not all_better_val
        verdicts[a] = promote
        print(f"{a:18s} vs {ctrl:12s} "
              f"final_val signs [{signs_val}] mean_delta {pv['mean_delta']:+.4f} "
              f"CI[{pv['ci_low']:+.4f},{pv['ci_high']:+.4f}] excl0={pv['excludes_zero']}")
        tag = ("PROMOTE (scale-1 pilot)" if promote
               else "PARK; slope-only edge -> human review" if slope_only
               else "PARK (negative result)")
        print(f"{'':18s} {'':15s} late_slope signs [{signs_slp}]  "
              f"speed {tps_ratio:.2f}x vram {vram_ratio:.2f}x  -> {tag}")

    print("\n## Verdict")
    if any(verdicts.values()):
        for a, v in verdicts.items():
            if v:
                print(f"  PROMOTE: {a} -> optional scale-1 (~5M) pilot")
    else:
        print("  No mechanism clears the pre-registered gate at matched tokens.")
        print("  All PARKED as interesting negative results (per protocol).")


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else str(RESULTS / "real_corpus_lm.json")
    main(p)
