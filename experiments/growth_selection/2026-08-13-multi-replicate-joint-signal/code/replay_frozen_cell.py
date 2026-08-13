"""Zero-GPU cheapest-test replay: council 20260813-201249-council-830's
own final self-critique (R19, council.md lines 752/771/773) flags that
its elaborate ~1-week zero-GPU pre-flight package (grid audit, ACF/null
pilot, C33 floor, metric predeclaration...) is disproportionate for "a
single-GPU debug campaign with a pragmatic quality bar" -- and names
the actually-cheapest decisive test: replay the frozen median cell
(theta_L=1.8, theta_G=0.7, K=3) against the EXISTING single log RIGHT
NOW and report the admission count. If <2/stage, the whole N=4
campaign is dead before any GPU is touched.

This script does exactly that -- and ALSO surfaces a blocking data gap
the council's plan implicitly assumed away: grad_rms is NOT logged
per-round during growth phase in ANY existing run (only every 100
STEPS during BASE phase, a different training regime, 0 rows during
growth phase -- checked directly against
runs/kosu_a_gateless_debug*_launch.log). So theta_G cannot be replayed
against historical data at all; only the loss-side (theta_L) can.
Reported honestly as a loss-only proxy, not silently assumed to
satisfy the AND-rule's gradient half.

R_loss = |peak_smoothed_drop| / (|recent_smoothed_drop| + eps) >= theta_L
       (peak/recent form per council R11's units fix; equivalent to
       recent/peak <= 1/theta_L in this project's existing convention)

Admission event: R_loss >= theta_L holds for K consecutive rounds,
excluding the first ~10% and last ~10% of the stage (C33 start-floor /
C12 end-floor, both zero-init dip and tail-truncation artifacts).
"""
from __future__ import annotations

import json
from pathlib import Path

EPS = 1e-12
K = 3
START_FLOOR_FRAC = 0.10
END_FLOOR_FRAC = 0.10
SMOOTHING = 2  # matches the LIVE detector's existing smoothing this session

# theta_L grid (council's predeclared grid, C34); 1.8 is the frozen
# median-of-grid operating cell (C37/C38).
THETA_L_GRID = [1.3, 1.5, 1.8, 2.0, 2.5]


def load_val_losses(path: Path, lo: int, hi: int) -> list[float]:
    rows = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if lo <= d["round_index_global"] <= hi:
                rows.append(d["val_loss"])
    return rows


def replay(val_losses: list[float], theta_l: float) -> dict:
    drops = [val_losses[i - 1] - val_losses[i] for i in range(1, len(val_losses))]
    n = len(drops)
    start_floor = int(n * START_FLOOR_FRAC)
    end_floor = int(n * END_FLOOR_FRAC)
    eligible_lo, eligible_hi = start_floor, n - end_floor  # [lo, hi)

    peak = None
    consec = 0
    admission_windows = []  # each K-run qualifying window's END index
    first_admission_idx = None
    for i in range(n):
        if i + 1 < 2 * SMOOTHING:
            consec = 0
            continue
        recent = drops[max(0, i - SMOOTHING + 1) : i + 1]
        current = sum(recent) / len(recent)
        if peak is None:
            opening = drops[:SMOOTHING]
            opening_mean = sum(opening) / len(opening)
            peak = max(opening_mean, current)
        else:
            peak = max(peak, current)

        eligible = eligible_lo <= i < eligible_hi
        r_loss = abs(peak) / (abs(current) + EPS) if eligible else None
        holds = eligible and r_loss is not None and r_loss >= theta_l and current > 0
        if holds:
            consec += 1
            if consec >= K:
                admission_windows.append(i)
                if first_admission_idx is None:
                    first_admission_idx = i
                consec = 0  # non-overlapping windows, conservative count
        else:
            consec = 0

    return {
        "n_drops": n,
        "eligible_range": (eligible_lo, eligible_hi),
        "n_admission_windows": len(admission_windows),
        "first_admission_round_offset": first_admission_idx,
    }


def main() -> None:
    v1 = Path("runs/kosu_a_gateless_debug/round_log.jsonl")
    v2 = Path("runs/kosu_a_gateless_debug_v2/round_log.jsonl")

    stages = [
        ("v1 Lego1 (buggy-detector run, raw val_loss only)", v1, 21, 489),
        ("v2 base (pre-Lego1)", v2, 0, 164),
        ("v2 Lego1", v2, 165, 348),
        ("v2 Lego2", v2, 349, 716),
    ]

    print(f"{'stage':45s} {'theta_L':>8s} {'n_drops':>8s} {'admissions':>11s} {'first@offset':>13s}")
    for name, path, lo, hi in stages:
        losses = load_val_losses(path, lo, hi)
        if len(losses) < 5:
            print(f"{name:45s}  (insufficient rows: {len(losses)})")
            continue
        for theta_l in THETA_L_GRID:
            r = replay(losses, theta_l)
            marker = "  <-- frozen median cell" if theta_l == 1.8 else ""
            print(
                f"{name:45s} {theta_l:8.1f} {r['n_drops']:8d} "
                f"{r['n_admission_windows']:11d} "
                f"{str(r['first_admission_round_offset']):>13s}{marker}"
            )
        print()


if __name__ == "__main__":
    main()
