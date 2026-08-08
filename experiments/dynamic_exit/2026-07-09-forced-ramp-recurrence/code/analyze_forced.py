"""Paired equal-token analysis for the forced-ramp recurrence screen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
PRIOR_EXPERIMENT = (
    HERE.parents[1] / "2026-07-08-saturated-macro-stages"
)


def _progress(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def nearest_control_horizon(target_tokens: int, *, seed: int = 0) -> int:
    """Snap a requested horizon to an existing paired-control eval point."""
    control = _progress(
        PRIOR_EXPERIMENT
        / "results"
        / "continue_control"
        / f"seed{seed}"
        / "progress.json"
    )
    positive = [
        int(point["rel_tokens"])
        for point in control["history"]
        if int(point["rel_tokens"]) > 0
    ]
    if not positive:
        raise ValueError("paired control has no positive-token eval point")
    return min(positive, key=lambda tokens: abs(tokens - int(target_tokens)))


def _shared_point(
    control: dict,
    forced: dict,
    target_tokens: int,
) -> tuple[dict, dict]:
    control_points = {
        int(point["rel_tokens"]): point for point in control["history"]
    }
    forced_points = {
        int(point["rel_tokens"]): point for point in forced["history"]
    }
    common = sorted(set(control_points) & set(forced_points))
    if not common:
        raise ValueError("arms have no common equal-token evaluation point")
    horizon = min(common, key=lambda tokens: abs(tokens - int(target_tokens)))
    return control_points[horizon], forced_points[horizon]


def analyze(*, seeds: list[int], target_tokens: int) -> dict:
    rows = []
    for seed in seeds:
        control = _progress(
            PRIOR_EXPERIMENT
            / "results"
            / "continue_control"
            / f"seed{seed}"
            / "progress.json"
        )
        forced = _progress(
            EXPERIMENT
            / "results"
            / "forced_ramp"
            / f"seed{seed}"
            / "progress.json"
        )
        control_start = min(
            control["history"], key=lambda point: int(point["rel_tokens"])
        )
        forced_start = min(
            forced["history"], key=lambda point: int(point["rel_tokens"])
        )
        control_end, forced_end = _shared_point(
            control, forced, target_tokens
        )
        compared_tokens = int(control_end["rel_tokens"])

        control_drop = float(control_start["val_loss"]) - float(
            control_end["val_loss"]
        )
        forced_drop = float(forced_start["val_loss"]) - float(
            forced_end["val_loss"]
        )
        rows.append(
            {
                "seed": seed,
                "compared_tokens": compared_tokens,
                "control_val_loss": float(control_end["val_loss"]),
                "forced_val_loss": float(forced_end["val_loss"]),
                "control_loss_drop": control_drop,
                "forced_loss_drop": forced_drop,
                "forced_advantage_in_loss_drop": forced_drop - control_drop,
                "control_wall_s": float(control_end["wall_s"]),
                "forced_wall_s": float(forced_end["wall_s"]),
                "forced_to_control_wall_ratio": (
                    float(forced_end["wall_s"])
                    / max(float(control_end["wall_s"]), 1e-9)
                ),
            }
        )

    positive_all = all(
        row["forced_advantage_in_loss_drop"] > 0.0 for row in rows
    )
    verdict = {
        "target_tokens": int(target_tokens),
        "rows": rows,
        "positive_for_all_seeds": positive_all,
        "decision": "PROMOTE_TO_50M" if positive_all else "PARK",
    }
    output = EXPERIMENT / "results" / "paired_analysis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(verdict, indent=2) + "\n")
    temporary.replace(output)
    return verdict


def _seeds(value: str) -> list[int]:
    if "-" in value:
        start, end = (int(part) for part in value.split("-", 1))
        return list(range(start, end + 1))
    return [int(part) for part in value.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0-2")
    parser.add_argument("--tokens", type=float, default=20e6)
    args = parser.parse_args()
    verdict = analyze(
        seeds=_seeds(args.seeds),
        target_tokens=int(args.tokens),
    )
    for row in verdict["rows"]:
        print(
            f"seed{row['seed']}: control {row['control_val_loss']:.6f}, "
            f"forced {row['forced_val_loss']:.6f}, "
            f"drop advantage "
            f"{row['forced_advantage_in_loss_drop']:+.6f}, "
            f"wall ratio {row['forced_to_control_wall_ratio']:.2f}x"
        )
    print(f"decision: {verdict['decision']}")


if __name__ == "__main__":
    main()
