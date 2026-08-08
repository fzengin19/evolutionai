#!/usr/bin/env python3
"""Materialize N50/N125/N400 features against paired causal outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paired_predictor_dataset import materialize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observation-dataset", type=Path, action="append", required=True)
    parser.add_argument("--outcome-dataset", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-horizon", type=int, choices=(50, 125, 400), default=50)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = materialize(
        observation_paths=list(args.observation_dataset),
        outcome_path=args.outcome_dataset,
        protocol_path=args.protocol,
        output_path=args.output,
        feature_horizon=int(args.feature_horizon),
    )
    print(
        json.dumps(
            {key: payload[key] for key in ("primary_target", "feature_horizon", "counts")},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
