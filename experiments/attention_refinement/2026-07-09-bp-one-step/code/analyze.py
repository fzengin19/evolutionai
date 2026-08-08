"""Read results/real_corpus_lm.json and apply the PRE-REGISTERED verdict rule from
protocol.md (as amended 2026-07-09 BEFORE the claim-grade numbers were seen).

VERDICT comes from the GENERAL data condition, applied to EACH mechanism arm
(bp_refine_t1 fixed 1 hop; bp_adaptive_t4 content-gated up to 4 hops):
PROMOTE an arm only if ALL of:
  1. beats softmax on end-of-run val loss, sign-consistent across ALL seeds (n>=2);
  2. the FLOP-matched softmax_wide is NOT significantly better (paired CI);
  3. mean knob >= 0.01 (the gates actually opened);
  4. speed > 0.5x softmax, VRAM < 2x, zero NaN/Inf.
Otherwise PARK. Slope-only wins are flagged for human review, never auto-promoted.

SECONDARY (never promotes alone): hard_val_loss, difficulty-stratified per-window
deltas, hop_usage profile, knob trajectory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
KNOB_MIN = 0.01
N_QUANT = 5
MECH_ARMS = ("bp_adaptive_t4", "bp_refine_t1")


def _fmt(x, p=4):
    return "nan" if x is None or x != x else f"{x:.{p}f}"


def _table(pa, arms):
    hdr = f"{'arm':14s} {'params':>10s} {'end_val':>9s} {'hard_val':>9s} {'drop':>8s} " \
          f"{'tok/s':>8s} {'vram':>6s} {'nan':>4s} {'knob':>7s} {'ref_ratio':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for a in arms:
        m = pa[a]
        knob = m["knob"]["mean"] if m["knob"]["n"] else None
        rr = m["refine_ratio"]["mean"] if m["refine_ratio"]["n"] else None
        print(f"{a:14s} {int(m['params_total']['mean']):>10,} "
              f"{_fmt(m['final_val_loss']['mean']):>9s} "
              f"{_fmt(m['hard_val_loss']['mean']):>9s} "
              f"{_fmt(m['val_loss_drop']['mean']):>8s} "
              f"{int(m['tokens_per_sec']['mean']):>8,} "
              f"{int(m['peak_vram_mb']['mean']):>6,} "
              f"{int(m['nan_inf_count']['mean']):>4d} "
              f"{_fmt(knob):>7s} {_fmt(rr):>9s}")


def _paired(summ, raw, metric="final_val_loss"):
    for key, p in summ["paired"].items():
        a, ref = p["arm"], p["reference"]
        if metric not in p:
            continue
        av = [r[metric] for r in raw[a]]
        cv = [r[metric] for r in raw[ref]]
        d_val = [c - x for x, c in zip(av, cv)]
        signs = "".join("+" if v > 0 else "-" if v < 0 else "0" for v in d_val)
        pv = p[metric]
        print(f"  {a} vs {ref} [{metric}]: signs [{signs}] mean {pv['mean_delta']:+.4f} "
              f"CI[{pv['ci_low']:+.4f},{pv['ci_high']:+.4f}] -> {pv['verdict']}")


def _stratified(raw, arms):
    """Per-window deltas by difficulty quintile. Difficulty = CONSENSUS (mean across
    all arms) per-window loss, so the split does not favor any arm's own noise."""
    pairs = [(a, ref) for a in MECH_ARMS if a in raw
             for ref in ("softmax", "softmax_wide") if ref in raw]
    acc = {p: [[] for _ in range(N_QUANT)] for p in pairs}
    n_seeds = len(raw[arms[0]])
    for i in range(n_seeds):
        mats = {a: np.array(raw[a][i]["per_window_val_loss"]) for a in arms}
        consensus = np.mean([mats[a] for a in arms], axis=0)
        qs = np.array_split(np.argsort(consensus), N_QUANT)
        for (a, ref) in pairs:
            for qi, q in enumerate(qs):
                acc[(a, ref)][qi].append(float((mats[ref][q] - mats[a][q]).mean()))
    print(f"  difficulty quintile (1=easiest .. {N_QUANT}=hardest); + == mechanism better")
    for (a, ref), rows in acc.items():
        cells = []
        for qi, deltas in enumerate(rows):
            d = np.array(deltas)
            n_pos = int((d > 0).sum())
            cells.append(f"Q{qi+1} {d.mean():+.4f}({n_pos}/{len(d)}+)")
        print(f"  {a} vs {ref}: " + "  ".join(cells))


def _mechanism_diag(raw):
    for a in MECH_ARMS:
        if a not in raw:
            continue
        curves = [r["knob_curve"] for r in raw[a] if r.get("knob_curve")]
        if curves:
            last = np.mean([c[-1][1] for c in curves])
            mid = np.mean([c[len(c) // 2][1] for c in curves])
            still = "STILL RISING at horizon end" if last > mid * 1.15 else "plateaued"
            print(f"  {a}: knob mid {mid:.4f} -> end {last:.4f} ({still})")
        hops = [r["hop_usage"] for r in raw[a] if r.get("hop_usage")]
        if hops:
            mean_hops = np.mean(np.array(hops), axis=0)
            print(f"  {a}: hop usage (mean |gate| per hop 1..{len(mean_hops)}): "
                  + " ".join(f"{h:.4f}" for h in mean_hops))


def main(path):
    d = json.load(open(path))
    cfg = d["config"]
    arms = list(d["per_condition"][d["conditions"][0]]["per_arm"].keys())
    print(f"# real_corpus_lm  ({cfg['dim']}d x{cfg['n_blocks']}L, seq{cfg['seq_len']}, "
          f"{cfg['tokens_seen']:,} tokens/arm, seeds {d['seeds']}, "
          f"conditions {d['conditions']})")
    print(f"hard pools: {d['hard_pools']}\n")

    for cond in d["conditions"]:
        summ, raw = d["per_condition"][cond], d["raw"][cond]
        print(f"\n## condition: {cond}\n")
        _table(summ["per_arm"], arms)
        print()
        _paired(summ, raw, "final_val_loss")
        _paired(summ, raw, "hard_val_loss")
        print("\n  stratified per-window deltas (general val plan):")
        _stratified(raw, arms)
        print("\n  mechanism diagnostics:")
        _mechanism_diag(raw)

    # ---- pre-registered rule (GENERAL condition), per mechanism arm ----
    g_raw = d["raw"]["general"]
    g_sum = d["per_condition"]["general"]
    pa, sm = g_sum["per_arm"], g_sum["per_arm"]["softmax"]
    print(f"\n## Verdict (pre-registered, GENERAL condition)")
    promoted = []
    for bp in MECH_ARMS:
        if bp not in g_raw:
            continue
        av = [r["final_val_loss"] for r in g_raw[bp]]
        sv = [r["final_val_loss"] for r in g_raw["softmax"]]
        la = [r["late_slope"] for r in g_raw[bp]]
        ls = [r["late_slope"] for r in g_raw["softmax"]]
        d_val = [c - x for x, c in zip(av, sv)]
        d_slp = [c - x for x, c in zip(la, ls)]
        cond1 = all(v > 0 for v in d_val) and len(d_val) >= 2
        slope_only = all(v > 0 for v in d_slp) and len(d_slp) >= 2 and not cond1
        pw = g_sum["paired"][f"{bp}__vs__softmax_wide"]["final_val_loss"]
        cond2 = not (pw["excludes_zero"] and pw["mean_delta"] < 0)
        knob = pa[bp]["knob"]["mean"]
        cond3 = knob >= KNOB_MIN
        tps = pa[bp]["tokens_per_sec"]["mean"] / sm["tokens_per_sec"]["mean"]
        vram = pa[bp]["peak_vram_mb"]["mean"] / sm["peak_vram_mb"]["mean"]
        cond4 = tps > 0.5 and vram < 2.0 and pa[bp]["nan_inf_count"]["mean"] == 0
        print(f"\n  [{bp}]")
        print(f"  1. beats softmax all-seed sign-consistent : {cond1}")
        print(f"  2. FLOP-matched wide NOT significantly better : {cond2}")
        print(f"  3. knob moved (mean {knob:.4f} >= {KNOB_MIN}) : {cond3}")
        print(f"  4. cost acceptable (speed {tps:.2f}x, vram {vram:.2f}x) : {cond4}")
        if cond1 and cond2 and cond3 and cond4:
            print("  => PROMOTE")
            promoted.append(bp)
        elif slope_only and cond2 and cond3 and cond4:
            print("  => PARK; slope-only edge -> human review (not auto-promoted)")
        else:
            print("  => PARK as a negative result (per protocol; ties pre-authorized)")

    if promoted:
        print(f"\n  PROMOTED: {promoted} -> next: scale-1 (~5M) pilot candidacy"
              + (" + t2" if "bp_refine_t1" in promoted else ""))
    else:
        print("\n  No arm clears the gate at matched tokens; all PARKED.")

    h_raw = d["raw"].get("hard")
    if h_raw:
        for bp in MECH_ARMS:
            if bp not in h_raw:
                continue
            hv = [r["final_val_loss"] for r in h_raw[bp]]
            hs = [r["final_val_loss"] for r in h_raw["softmax"]]
            if all(c - x > 0 for x, c in zip(hv, hs)) and len(hv) >= 2 \
                    and bp not in promoted:
                print(f"  NOTE: {bp} wins sign-consistently on the HARD condition "
                      "while general does not promote -> targeted-domain signal, "
                      "human review.")


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else str(RESULTS / "real_corpus_lm.json")
    main(p)
