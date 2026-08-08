#!/usr/bin/env python3
"""Short 0.01 spot-check (200 steps) -- protocol amendment 2026-07-02.

User decision: no full third arm; a 200-step CRN-identical spot-check
tells whether 0.01 beats 0.005's anchor (fixed-stream val@200 = 5.7844).
Output goes to results/short_eta_0p01.jsonl -- deliberately NOT the
eta_*.jsonl pattern, so the pre-registered full-arm decision reader in
run_sweep.py never counts this partial-budget arm.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_CODE_DIR))
sys.path.insert(0, str(_CODE_DIR.parents[3]))

import torch

from run_sweep import EXP_DIR, _run_arm

from evolutionai.config.base_run import BASE_RUN_SPEC
from evolutionai.training.batch_policy import build_batch_plan

ETA = 0.01
STEPS = 200
EVAL_EVERY = 100
ANCHOR_VAL_200 = 5.784385013580322  # sf@0.005 full arm, same CRN plan


def main() -> int:
    if not torch.cuda.is_available():
        print("run_short: CUDA is mandatory (GPU-only experiment).", file=sys.stderr)
        return 3
    results_dir = EXP_DIR / "results"
    pinned = json.loads((results_dir / "plan.json").read_text(encoding="utf-8"))
    plan = build_batch_plan(
        target_tokens=int(pinned["plan"]["target_tokens_per_step"]),
        micro_batch=int(pinned["plan"]["micro_batch"]),
        seq_len=int(pinned["plan"]["seq_len"]),
    )
    out = results_dir / "short_eta_0p01.jsonl"
    out.unlink(missing_ok=True)
    summary = _run_arm(
        spec=BASE_RUN_SPEC, eta=ETA, plan=plan, steps=STEPS,
        eval_every=EVAL_EVERY, out_jsonl=out, device="cuda",
    )
    verdict = {
        "event": "short_verdict",
        "eta": ETA,
        "val_200": summary["final_val"],
        "anchor_0p005_val_200": ANCHOR_VAL_200,
        "beats_anchor": bool(
            summary["valid"] and summary["final_val"] < ANCHOR_VAL_200
        ),
    }
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(verdict, sort_keys=True) + "\n")
    print(json.dumps(verdict, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
