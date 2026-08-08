"""Durable continuation runner for forced two-pass macro-stage recurrence."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PRIOR_CODE = (
    HERE.parents[1] / "2026-07-08-saturated-macro-stages" / "code"
)
if str(PRIOR_CODE) not in sys.path:
    sys.path.insert(0, str(PRIOR_CODE))

import continue_runner as base

from analyze_forced import analyze, nearest_control_horizon
from forced_ramp_network import (
    DEFAULT_RAMP_STEPS,
    migrate_to_forced_ramp,
)

RESULTS = HERE.parent / "results"
ORIGINAL_BUILD_ARM = base.build_arm
RAMP_STEPS = DEFAULT_RAMP_STEPS


def build_forced_arm(
    arm: str,
    *,
    ponder_lambda: float = 0.0,
    device: str = "cuda",
) -> dict:
    """Restore the parent optimizer first, then wrap the loaded network."""
    del ponder_lambda
    if arm != "forced_ramp":
        raise ValueError(f"unsupported arm: {arm}")
    built = ORIGINAL_BUILD_ARM("continue_control", device=device)
    module, migration = migrate_to_forced_ramp(
        built["net"], ramp_steps=RAMP_STEPS
    )
    built["module"] = module
    built["report"] = {
        "arm": arm,
        **base.parent_reference(),
        **migration,
        "optimizer_param_count": int(
            sum(
                parameter.numel()
                for group in built["optimizer"].param_groups
                for parameter in group["params"]
            )
        ),
        "net_param_count": int(
            sum(parameter.numel() for parameter in module.parameters())
        ),
    }
    return built


def _seeds(value: str) -> list[int]:
    if "-" in value:
        start, end = (int(part) for part in value.split("-", 1))
        return list(range(start, end + 1))
    return [int(part) for part in value.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0-2")
    parser.add_argument("--tokens", type=float, default=20e6)
    parser.add_argument("--eval-tokens", type=float, default=5e6)
    parser.add_argument("--ramp-steps", type=int, default=DEFAULT_RAMP_STEPS)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    global RAMP_STEPS
    RAMP_STEPS = int(args.ramp_steps)
    seeds = _seeds(args.seeds)
    if not args.no_compile:
        torch._dynamo.config.recompile_limit = max(
            int(torch._dynamo.config.recompile_limit), 64
        )

    matched_tokens = nearest_control_horizon(int(args.tokens), seed=seeds[0])
    print(
        f"requested {int(args.tokens):,} tokens; paired control horizon "
        f"{matched_tokens:,} tokens",
        flush=True,
    )

    base.RESULTS = RESULTS
    base.build_arm = build_forced_arm
    for seed in seeds:
        base.run_arm(
            "forced_ramp",
            seed,
            tokens=matched_tokens,
            eval_tokens=int(args.eval_tokens),
            ponder_lambda=0.0,
            compile_model=False if args.no_compile else None,
        )

    verdict = analyze(seeds=seeds, target_tokens=matched_tokens)
    print("\nPAIRED SCREEN")
    for row in verdict["rows"]:
        print(
            f"  seed{row['seed']} drop advantage "
            f"{row['forced_advantage_in_loss_drop']:+.6f}, "
            f"wall ratio {row['forced_to_control_wall_ratio']:.2f}x"
        )
    print(f"  decision {verdict['decision']}", flush=True)


if __name__ == "__main__":
    main()
