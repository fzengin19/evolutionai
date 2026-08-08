#!/usr/bin/env python3
"""Shadow-replay the saturation detector over a REAL, completed base run.

The design review (council 20260730-152917-council-769) named this the weakest
link in the plan: a small-budget preflight with forced growth events certifies
the PLUMBING but says nothing about whether the saturation detector fires at the
right time -- or at all -- on natural production data. Judge-4 asked for "an
unforced production-data shadow detector segment".

That segment does not need a single GPU-second: `runs/base/scale_5` is a real
2.1B-token from-scratch run whose telemetry already recorded, at every val
event, the production rule's own condition trace (`cond_val_flat`,
`cond_min_tokens`, `cond_grad_balanced`, `rule_fired`) alongside `val_loss`.

This script reads that trace and answers two questions:
  1. Did the shipped rule ever fire on a real run, and if not, WHICH condition
     blocked it?
  2. Would `SlopeSaturationDetector` fire on the same val curve, and at what
     `slope_threshold`? (The shipped default is 1e-3.)

Read-only. Touches no run state.

    ~/.venvs/evolutionai-mamba/bin/python \
        experiments/lego_docking/2026-07-30-product-preflight/code/shadow_saturation_replay.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from evolutionai.growth.saturation_detector import SlopeSaturationDetector


RUNS = [
    Path("runs/base/scale_5"),
    Path("runs/base/main"),
]
# The shipped default is 1e-3; the neighbours show how far off it is.
THRESHOLDS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
RESULTS = Path(__file__).resolve().parents[1] / "results"


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def _val_events(run_dir: Path) -> list[dict]:
    path = run_dir / "telemetry.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "val":
            out.append(row)
    return out


def _first_fire(history: list[float], threshold: float) -> int | None:
    """Index of the first val event where the detector would fire."""
    det = SlopeSaturationDetector(slope_threshold=threshold)
    for i in range(1, len(history) + 1):
        if det.should_grow(history=history[:i]):
            return i - 1
    return None


def main() -> int:
    report = {"git_head": _git_head(), "runs": {}}

    for run_dir in RUNS:
        events = _val_events(run_dir)
        if not events:
            report["runs"][str(run_dir)] = {"status": "no val events"}
            continue

        losses = [float(e["val_loss"]) for e in events]
        fired = [e for e in events if e.get("rule_fired")]

        # Which condition blocked the shipped rule, counted over all events.
        blocked = {}
        for cond in ("cond_val_flat", "cond_min_tokens", "cond_grad_balanced"):
            vals = [e.get(cond) for e in events if cond in e]
            if vals:
                blocked[cond] = {
                    "true": sum(1 for v in vals if v),
                    "of": len(vals),
                }

        replay = {}
        for th in THRESHOLDS:
            idx = _first_fire(losses, th)
            replay[f"{th:g}"] = (
                None if idx is None
                else {
                    "first_fire_at_val_event": idx,
                    "step": events[idx].get("step"),
                    "tokens": events[idx].get("tokens"),
                    "val_loss": losses[idx],
                }
            )

        improvements = [
            e["sma_improvement"] for e in events
            if e.get("sma_improvement") is not None
        ]

        entry = {
            "val_events": len(events),
            "tokens_span": [events[0].get("tokens"), events[-1].get("tokens")],
            "val_loss_span": [losses[0], losses[-1]],
            "shipped_rule_fired": len(fired),
            "condition_true_counts": blocked,
            "last_sma_improvement": improvements[-1] if improvements else None,
            "slope_detector_first_fire_by_threshold": replay,
        }
        report["runs"][str(run_dir)] = entry

        print(f"\n=== {run_dir} ===")
        print(f"val olayi: {entry['val_events']}   "
              f"token: {entry['tokens_span'][0]:,} -> {entry['tokens_span'][1]:,}")
        print(f"val_loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
        print(f"URETIM KURALI ATESLEDI MI: {len(fired)} kez")
        for cond, c in blocked.items():
            print(f"  {cond}: {c['true']}/{c['of']} True")
        if improvements:
            print(f"  son sma_improvement: {improvements[-1]:.6f}")
        print("  SlopeSaturationDetector ilk ateşleme:")
        for th, hit in replay.items():
            if hit is None:
                print(f"    slope_threshold={th:<7} -> HIC ATESLEMEZ")
            else:
                print(f"    slope_threshold={th:<7} -> adim {hit['step']}, "
                      f"{hit['tokens']:,} token, val {hit['val_loss']:.4f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "shadow_saturation_replay.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nartefakt: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
