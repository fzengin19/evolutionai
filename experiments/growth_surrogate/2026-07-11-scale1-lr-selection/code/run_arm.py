#!/usr/bin/env python3
"""Run one registered arm from the scale-1 learning-rate protocol."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[4]
HARNESS_PATH = (
    ROOT
    / "experiments/growth_surrogate/2026-07-11-scale1-mb1536-lr-sanity/code/run_arm.py"
)


def _load_harness():
    spec = importlib.util.spec_from_file_location("scale1_arm_harness", HARNESS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load shared arm harness: {HARNESS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("qualify", "compare"), required=True)
    parser.add_argument("--eta", type=float, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if args.stage == "qualify":
        if args.eta != 0.01:
            parser.error("the registered qualification arm uses eta=0.01")
        steps, eval_every = 20, 20
    else:
        if args.eta not in (0.005, 0.01, 0.015):
            parser.error("the registered comparison arms are 0.005, 0.01, and 0.015")
        steps, eval_every = 600, 100

    harness = _load_harness()
    out = (
        EXP_DIR
        / "results"
        / args.stage
        / f"mb768_eta_{str(args.eta).replace('.', 'p')}.jsonl"
    )
    return harness.run_arm(
        float(args.eta),
        out,
        bool(args.overwrite),
        micro_batch=768,
        steps=steps,
        warmup_steps=200,
        eval_every=eval_every,
    )


if __name__ == "__main__":
    raise SystemExit(main())
