"""Kill screen (council-mandated): does the memorization regime happen AT ALL?

The whole pilot compares arms on their resistance to over-fitting under
data repetition. If the pure-AR control never actually over-fits in our
budget, there is nothing to be resistant to and the 15-run grid measures
noise. So ONE pure-AR run at full budget is the gate, and it must clear
both of these BEFORE the grid is allowed to run:

  1. Held-out AR CE turns up: it reaches a minimum and then RISES across
     at least three consecutive checkpoint intervals (one noisy upturn is
     not enough -- council judge point 2).
  2. The training probe saturates: probe CE keeps falling while held-out
     CE rises, and the memorization gap widens materially.

A FAIL here is a real result, not a setback: it says this budget/model/
slice cannot express the phenomenon, and the grid must be resized (more
repetitions, smaller slice, or more steps) before it means anything.

Usage: python .../code/kill_screen.py [--steps N] [--repetitions R]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from dual_objective_run import ArmSpec, RunConfig, train_arm  # noqa: E402
from repeated_corpus import (  # noqa: E402
    TokenSlice,
    fixed_eval_windows,
    slice_tokens_for,
)

OUT = HERE.parent / "results" / "kill_screen.json"

MIN_RISE_INTERVALS = 3  # consecutive rising checkpoints required
MIN_RISE_NATS = 0.02  # final held-out CE minus its minimum
MIN_GAP_NATS = 0.20  # held-out CE minus training-probe CE at the end


def _verdict(curve: list[dict]) -> dict:
    heldout = [point["heldout_ar_ce"] for point in curve]
    probe = [point["train_probe_ar_ce"] for point in curve]
    min_index = min(range(len(heldout)), key=lambda i: heldout[i])
    tail = heldout[min_index:]
    longest_rise, run = 0, 0
    for earlier, later in zip(tail, tail[1:]):
        run = run + 1 if later > earlier else 0
        longest_rise = max(longest_rise, run)
    rise_nats = heldout[-1] - heldout[min_index]
    gap = heldout[-1] - probe[-1]
    checks = {
        "heldout_turns_up_before_end": min_index < len(heldout) - 1,
        "consecutive_rising_intervals": longest_rise >= MIN_RISE_INTERVALS,
        "rise_is_material": rise_nats >= MIN_RISE_NATS,
        "probe_still_falling_at_end": probe[-1] < probe[max(0, min_index)],
        "memorization_gap_material": gap >= MIN_GAP_NATS,
    }
    return {
        "min_heldout_ce": heldout[min_index],
        "min_heldout_step": curve[min_index]["step"],
        "final_heldout_ce": heldout[-1],
        "final_probe_ce": probe[-1],
        "rise_after_minimum_nats": rise_nats,
        "longest_consecutive_rise_intervals": longest_rise,
        "final_memorization_gap_nats": gap,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--repetitions", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA required (GPU tests are mandatory)", file=sys.stderr)
        return 2
    device = torch.device("cuda")

    cfg = RunConfig()
    if args.steps is not None:
        cfg = replace(cfg, steps=args.steps)

    slice_tokens = slice_tokens_for(
        steps=cfg.steps,
        seqs_per_step=cfg.seqs_per_step,
        seq_len=cfg.seq_len,
        target_repetitions=args.repetitions,
    )
    train_corpus = TokenSlice(
        REPO / cfg.train_data,
        seq_len=cfg.seq_len,
        offset_tokens=cfg.train_offset_tokens,
        n_tokens=slice_tokens,
    )
    heldout_corpus = TokenSlice(
        REPO / cfg.heldout_data,
        seq_len=cfg.seq_len,
        offset_tokens=cfg.heldout_offset_tokens,
        n_tokens=cfg.heldout_tokens,
    )
    print(
        f"kill screen: pure AR, seed={args.seed}, repetitions={args.repetitions}, "
        f"slice={train_corpus.n_tokens:,} tokens "
        f"({train_corpus.n_windows:,} windows), steps={cfg.steps}, "
        f"total={cfg.steps * cfg.tokens_per_step:,} tokens",
        flush=True,
    )

    record = train_arm(
        cfg=cfg,
        spec=ArmSpec(name="ar", alpha_ar=1.0),
        seed=args.seed,
        train_corpus=train_corpus,
        heldout_corpus=heldout_corpus,
        heldout_starts=fixed_eval_windows(heldout_corpus, cfg.eval_windows, seed=4242),
        train_probe_starts=fixed_eval_windows(
            train_corpus, cfg.eval_windows, seed=4243
        ),
        device=device,
    )
    verdict = _verdict(record["curve"])
    payload = {
        "target_repetitions": args.repetitions,
        "realised_ar_repetitions": record["ar_repetitions"],
        "slice_tokens": record["train_slice_tokens"],
        "params_unique": record["params_unique"],
        "wall_sec": record["wall_sec"],
        "tokens_per_sec": record["tokens_per_sec"],
        "peak_vram_mb": record["peak_vram_mb"],
        "thresholds": {
            "min_rise_intervals": MIN_RISE_INTERVALS,
            "min_rise_nats": MIN_RISE_NATS,
            "min_gap_nats": MIN_GAP_NATS,
        },
        "verdict": verdict,
        "curve": record["curve"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print()
    for name, ok in verdict["checks"].items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print()
    print(
        "GATE PASSED -- the memorization regime is reachable; the grid may run."
        if verdict["passed"]
        else "GATE FAILED -- this budget cannot express over-fitting. "
        "Resize (more repetitions / smaller slice / more steps) before the grid."
    )
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
