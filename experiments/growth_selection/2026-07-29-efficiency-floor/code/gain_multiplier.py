from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import replay


def depth_of(row: dict[str, Any]) -> int | None:
    value = (row.get("candidate_genome") or {}).get("depth")
    return value if isinstance(value, int) else None


def measure_multipliers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n50 = {str(row["candidate_id"]): row for row in rows if row.get("N") == 50}
    by_depth: dict[int, list[float]] = defaultdict(list)
    censored: dict[str, int] = defaultdict(int)
    for row in rows:
        if row.get("N") != 125:
            continue
        candidate = str(row["candidate_id"])
        if candidate not in n50:
            censored["missing_N50"] += 1
            continue
        low = replay.feat(n50[candidate], "loss_drop_vs_base_last_window")
        high = replay.feat(row, "loss_drop_vs_base_last_window")
        depth = depth_of(row)
        if low is None or high is None or depth is None:
            censored["missing_needed_field"] += 1
        elif low <= 0:
            censored["nonpositive_N50_drop"] += 1
        else:
            by_depth[depth].append(high / low)
    return {
        "by_depth": {str(depth): {"median_multiplier": statistics.median(values), "n": len(values), "censored_count": 0, "insufficient_n": len(values) < replay.MIN_REPORT_N} for depth, values in sorted(by_depth.items())},
        "censored": dict(censored),
    }


def evaluate_rescaled(rows: list[dict[str, Any]], multipliers: dict[str, Any], manifest: dict[str, Any] | None) -> dict[str, Any]:
    outcomes = {rung: replay.evaluation_rows(rows, rung) for rung in (125, 400)}
    result = {}
    factors = {int(depth): cell["median_multiplier"] for depth, cell in multipliers["by_depth"].items()}
    for generation in sorted({row.get("generation_id") for row in rows if row.get("N") == 50}):
        rows_for_generation = [row for row in rows if row.get("generation_id") == generation]
        pool = []
        censored = 0
        for row in rows_for_generation:
            if not replay.completed_n50(row):
                continue
            passed, _ = replay.health_gate(row)
            drop = replay.feat(row, "loss_drop_vs_base_last_window")
            depth = depth_of(row)
            if passed and drop is not None and depth in factors:
                pool.append((drop * factors[depth], row))
            elif passed:
                censored += 1
        k, source = replay.promotion_quota(rows_for_generation, manifest)
        selected = [row for _, row in sorted(pool, key=lambda item: item[0], reverse=True)[:k]]
        metrics = replay.evaluate_cell([row for _, row in pool], selected, outcomes, k)
        metrics.update({"pool_n": len(pool), "censored_count": censored, "k": k, "quota_source": source})
        result[str(generation)] = metrics
    return result


def gain_report(scale: str) -> dict[str, Any]:
    rows, identity = replay.load_verified_dataset(scale)
    multipliers = measure_multipliers(rows)
    manifest_path = replay.DATASETS[scale].parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    return {"scale": scale, "input": identity, "manifest_input": replay.input_identity(manifest_path) if manifest is not None else None, "gain_multiplier": multipliers, "rescaled_ranking_alternative": evaluate_rescaled(rows, multipliers, manifest)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(replay.DATASETS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected = f"gain_multiplier_{args.scale}_{len(replay.TAUS)}tau.json"
    if args.output.name != expected:
        raise ValueError(
            f"gain result filename must be {expected!r} (scale and {len(replay.TAUS)}tau "
            f"count required), got {args.output.name!r}"
        )
    replay.refuse_overwrite(args.output, json.dumps(gain_report(args.scale), indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
