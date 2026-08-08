"""Compare the new arm to the existing historical base telemetry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
HISTORICAL = REPO / "runs" / "base" / "main-backup-57m-5b-train" / "telemetry.jsonl"


def _events(path: Path) -> list[dict]:
    output = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            try:
                output.append(json.loads(raw))
            except ValueError:
                continue
    return output


def analyze(run_dir: Path) -> dict:
    historical = {
        int(event["step"]): float(event["val_loss"])
        for event in _events(HISTORICAL)
        if event.get("event") == "val"
    }
    experiment_events = _events(run_dir / "telemetry.jsonl")
    experiment = {
        int(event["step"]): float(event["val_loss"])
        for event in experiment_events
        if event.get("event") == "val"
    }
    policy = {
        int(event["step"]): event
        for event in experiment_events
        if event.get("event") == "dynamic_exit"
    }
    common = sorted(set(historical) & set(experiment))
    rows = [
        {
            "step": step,
            "historical_val_loss": historical[step],
            "coadaptive_val_loss": experiment[step],
            "historical_minus_coadaptive": (historical[step] - experiment[step]),
            "policy": policy.get(step),
        }
        for step in common
    ]
    verdict = {
        "historical_run": str(HISTORICAL.parent),
        "experiment_run": str(run_dir),
        "rows": rows,
        "closing_step": rows[-1]["step"] if rows else None,
        "promising_at_closing_step": bool(rows and rows[-1]["historical_minus_coadaptive"] > 0.0),
    }
    output = run_dir / "matched_analysis.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(verdict, indent=2) + "\n")
    temporary.replace(output)
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    verdict = analyze(args.run_dir)
    for row in verdict["rows"]:
        print(
            f"step {row['step']:>5}: base {row['historical_val_loss']:.6f} "
            f"coadaptive {row['coadaptive_val_loss']:.6f} "
            f"delta {row['historical_minus_coadaptive']:+.6f}"
        )


if __name__ == "__main__":
    main()
