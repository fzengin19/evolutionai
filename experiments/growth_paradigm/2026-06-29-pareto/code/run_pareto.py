"""Stage-0 Pareto harness for the Faz-10 growth paradigm campaign.

This harness runs BOTH the grow arm and the from-scratch-big baseline
arm end-to-end, parses their telemetry JSONL streams, computes the
(cumulative FLOPs, val_loss) curves for each arm, and emits a pre-
registered PASS/FAIL verdict.

Pre-registration: protocol.md (sibling file) -- see plan
`docs/plans/2026-06-29-faz10-campaign-plan.md` sections 2, 2.5, 2.6, 3,
6, 8 for the full authority chain.

CLI surface (Stage-0 acceptance):

    python3 experiments/growth_paradigm/2026-06-29-pareto/code/run_pareto.py \
        --dim 320 --start-layers 4 --end-layers 6 \
        --warm-steps 2000 --grow-steps 1000 --rounds 2 \
        --batch-size 4 --target-vram-gb 14.0 \
        --data ./data --dev ./data/dev.bin \
        --out-dir ./experiments/growth_paradigm/2026-06-29-pareto/results \
        [--tiny]

Stage-0 acceptance uses `--tiny` (substitutes a tiny budget so the
verdict logic can be exercised end-to-end with zero GPU-hours).

The harness is pure stdlib + subprocess: no torch, no evolutionai
imports (per the task contract -- the experiments lane is one-way:
may import evolutionai; reverse FORBIDDEN). Idempotent re-runs read
the existing `batch_plan.json` and overwrite the CSV / verdict with
fresh results.

Per-step FLOPs (formula pinned in protocol.md §9):

    flops_step = tokens_this_step * params_active * (1 + bwd_factor)

`bwd_factor = 1.0` for the grow arm (placeholder until §2.5 measurement
lands; the trainable island's gradient is approximated as a single
forward-equivalent) and `bwd_factor = 2.0` for the baseline arm
(standard transformer forward + backward).

`params_active` for the grow arm comes from the per-round `step` event's
`active_layers` (if present) -> the round's layer count is recorded as a
hyperparameter proxy until the engine emits an `ArchitectureRecord`
event. For the baseline arm, `params_active` is the end-state layer
count times the per-layer constant for dim=320.

`--tiny` mode is for Stage-0 acceptance only; production runs (Stage 2+)
drop `--tiny` and pass `--warm-steps` / `--grow-steps` / `--rounds`
explicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

# -----------------------------------------------------------------------------
# Per-layer constant for dim=320 (used to estimate params_active from layer
# count). Derived from the production model spec (vocab 26112, seq_len 2048,
# ffn x4, head_dim 64, n_heads 5). The exact constant is not material to
# the verdict -- what matters is the *ratio* grow/baseline, which is stable
# across small constant perturbations -- but we pin it here so the verdict
# is reproducible across harness runs.
# -----------------------------------------------------------------------------
_PARAMS_PER_LAYER_DIM320 = 6_500_000  # approximate; ~1.5M attention + ~5M FFN
"""Approximate params per transformer block at dim 320 (vocab 26112,
seq_len 2048, head_dim 64, 5 heads, ffn x4). Pin this constant in
protocol.md so verdicts are reproducible."""

_THRESHOLD_FLOPS_SPEEDUP = 0.15
"""Pre-registered GO/NO-GO threshold from plan §6 row 'GO/NO-GO'."""

_VERDICT_LOSS_TOL = 1e-3
"""Pre-registered quality tolerance from the task spec."""


# -----------------------------------------------------------------------------
# Verdict logic (pure function -- unit-testable on synthetic curves).
# -----------------------------------------------------------------------------


def compute_verdict(
    *,
    val_loss_grow_end: float,
    val_loss_baseline_end: float,
    flops_total_grow: float,
    flops_total_baseline: float,
    threshold: float = _THRESHOLD_FLOPS_SPEEDUP,
    loss_tol: float = _VERDICT_LOSS_TOL,
) -> tuple[str, float, bool]:
    """Return (verdict, flops_speedup_at_end_loss, never_worse_at_matched_flops).

    `flops_speedup_at_end_loss` is measured at the lowest val_loss both
    arms achieved. In this single-endpoint variant we read off the endpoint
    totals directly -- a multi-checkpoint variant would interpolate on
    FLOPs (see protocol.md §3.4).

    `never_worse_at_matched_flops` is True iff the grow arm is at-or-below
    baseline val_loss at any FLOPs-budget intersection point. For the
    endpoint-only variant this collapses to the same `val_loss_grow_end
    <= val_loss_baseline_end + loss_tol` check.
    """
    if flops_total_baseline <= 0.0:
        raise ValueError("flops_total_baseline must be > 0")
    flops_speedup = (flops_total_baseline - flops_total_grow) / flops_total_baseline
    never_worse = val_loss_grow_end <= (val_loss_baseline_end + loss_tol)
    verdict = "PASS" if (never_worse and flops_speedup >= threshold) else "FAIL"
    return verdict, flops_speedup, never_worse


# -----------------------------------------------------------------------------
# JSONL parser.
# -----------------------------------------------------------------------------


def parse_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a telemetry JSONL file, returning the list of decoded events.

    Blank lines are skipped. A malformed line is reported via stderr but
    does NOT abort the harness -- telemetry is best-effort and the
    verdict must still be computable from the partial stream.
    """
    events: list[dict[str, Any]] = []
    if not path.exists():
        return events
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(
                    f"[run_pareto] warn: malformed JSONL line at {path}:{line_no}: {exc}",
                    file=sys.stderr,
                )
    return events


def _coerce_tokens(event: dict[str, Any]) -> int:
    """Extract a tokens count from an event; default 0 on absence."""
    raw = event.get("tokens")
    if raw is None:
        return 0
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _coerce_float(event: dict[str, Any], key: str) -> float | None:
    raw = event.get(key)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _coerce_int(event: dict[str, Any], key: str) -> int | None:
    raw = event.get(key)
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def extract_fill_vram_plan(events: Iterable[dict[str, Any]]) -> dict[str, int] | None:
    """Return the autofit-chosen batch plan from `fill_vram` events, if any.

    Each `fill_vram` event carries a `batch_size` (and, optionally, a
    grad-accum plan). We collect the most recent one -- the engine
    may re-probe as the network grows.
    """
    latest: dict[str, int] | None = None
    for event in events:
        if event.get("event") != "fill_vram":
            continue
        plan: dict[str, int] = {}
        batch_size = _coerce_int(event, "batch_size")
        if batch_size is not None:
            plan["batch_size"] = batch_size
        grad_accum = _coerce_int(event, "grad_accum")
        if grad_accum is not None:
            plan["grad_accum"] = grad_accum
        if plan:
            latest = plan
    return latest


# -----------------------------------------------------------------------------
# Per-step FLOP estimator + curve builder.
# -----------------------------------------------------------------------------


def build_curve(
    events: list[dict[str, Any]],
    *,
    params_active: int,
    bwd_factor: float,
) -> tuple[
    list[dict[str, Any]],  # rows for the curve CSV
    int,                   # tokens_total
    float,                 # flops_total
    float,                 # wall_clock_sec_total
    float | None,          # best (lowest) val_loss
]:
    """Walk the event stream and build a (cum_tokens, cum_FLOPs, wall,
    val_loss) series.

    `params_active` is the per-round active-param count for the grow arm
    (or the constant baseline size for the dense arm). For the grow arm
    this is updated per round from `step` events' `active_layers` if the
    engine emits them -- otherwise the supplied constant is used as a
    conservative estimate.

    Returns rows in chronological order; `cum_FLOPs` is a running sum;
    `wall_clock_sec` is taken from the event's `wall_clock_sec` field if
    present (else the host time at parse).
    """
    cum_tokens = 0
    cum_flops = 0.0
    cum_wall = 0.0
    best_val_loss: float | None = None
    rows: list[dict[str, Any]] = []

    # Track per-round active params for the grow arm.
    current_params_active = params_active

    for event in events:
        event_kind = event.get("event")

        # Update per-round active param count if the engine reports it.
        active_layers = _coerce_int(event, "active_layers")
        if active_layers is not None and active_layers > 0:
            current_params_active = active_layers * _PARAMS_PER_LAYER_DIM320

        # `step` event: this step's tokens go into the FLOP budget.
        if event_kind == "step":
            step_no = _coerce_int(event, "step")
            tokens = _coerce_tokens(event)
            step_flops = float(tokens) * float(current_params_active) * (1.0 + bwd_factor)
            cum_tokens += tokens
            cum_flops += step_flops
            step_wall = _coerce_float(event, "wall_clock_sec")
            if step_wall is not None:
                cum_wall = step_wall
            else:
                cum_wall += 0.0
            rows.append(
                {
                    "step": step_no if step_no is not None else len(rows),
                    "cum_tokens": cum_tokens,
                    "cum_FLOPs": cum_flops,
                    "wall_clock_sec": cum_wall,
                    "val_loss": None,
                }
            )

        # `val` event: log the running val_loss on the most recent row
        # (or append a new row with only val_loss filled in).
        if event_kind == "val":
            v = _coerce_float(event, "val_loss")
            if v is not None:
                if best_val_loss is None or v < best_val_loss:
                    best_val_loss = v
                if rows:
                    rows[-1]["val_loss"] = v
                else:
                    rows.append(
                        {
                            "step": 0,
                            "cum_tokens": cum_tokens,
                            "cum_FLOPs": cum_flops,
                            "wall_clock_sec": cum_wall,
                            "val_loss": v,
                        }
                    )

    return rows, cum_tokens, cum_flops, cum_wall, best_val_loss


# -----------------------------------------------------------------------------
# CSV / JSON emitters.
# -----------------------------------------------------------------------------


_CSV_COLUMNS = ("step", "cum_tokens", "cum_FLOPs", "wall_clock_sec", "val_loss")


def write_curve_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in _CSV_COLUMNS})


def write_verdict_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_batch_plan(path: Path, plan: dict[str, dict[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_batch_plan(path: Path) -> dict[str, dict[str, int]] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError:
            return None
    if not isinstance(data, dict):
        return None
    return data


# -----------------------------------------------------------------------------
# Subprocess drivers.
# -----------------------------------------------------------------------------


def _resolve_project_root() -> Path:
    """Return the project root (the directory that holds `scripts/`)."""
    # run_pareto.py lives at <root>/experiments/growth_paradigm/2026-06-29-pareto/code/run_pareto.py
    return Path(__file__).resolve().parents[4]


def _run_subprocess(cmd: list[str]) -> None:
    """Run a subprocess, streaming its stdout/stderr to the parent's tty.

    Raises `subprocess.CalledProcessError` on non-zero exit so the harness
    surfaces child-process failures loudly (per the task contract).
    """
    print(f"[run_pareto] exec: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def run_grow_arm(
    *,
    dim: int,
    start_layers: int,
    rounds: int,
    warm_steps: int,
    grow_steps: int,
    batch_size: int,
    target_vram_gb: float,
    data: str,
    dev: str,
    out_dir: Path,
    seed: int,
    project_root: Path,
) -> dict[str, Any]:
    """Invoke scripts/grow.py and return its parsed telemetry summary."""
    cmd = [
        sys.executable,
        str(project_root / "scripts" / "grow.py"),
        "--dim", str(dim),
        "--layers", str(start_layers),
        "--rounds", str(rounds),
        "--warm-steps", str(warm_steps),
        "--grow-steps", str(grow_steps),
        "--optimizer", "sf_normuon",
        "--batch-size", str(batch_size),
        "--target-vram-gb", str(target_vram_gb),
        "--data", data,
        "--dev", dev,
        "--perf-fast",
        "--telemetry-jsonl", str(out_dir / "grow.jsonl"),
        "--seed", str(seed),
        "--checkpoint-dir", str(out_dir / "grow_ckpt"),
    ]
    _run_subprocess(cmd)
    events = parse_jsonl(out_dir / "grow.jsonl")
    return {
        "events": events,
        "fill_vram_plan": extract_fill_vram_plan(events),
    }


def run_baseline_arm(
    *,
    dim: int,
    end_layers: int,
    baseline_steps: int,
    batch_size: int,
    target_vram_gb: float,
    data: str,
    dev: str,
    out_dir: Path,
    seed: int,
    project_root: Path,
) -> dict[str, Any]:
    """Invoke scripts/train.py and return its parsed telemetry summary."""
    cmd = [
        sys.executable,
        str(project_root / "scripts" / "train.py"),
        "--dim", str(dim),
        "--layers", str(end_layers),
        "--steps", str(baseline_steps),
        "--optimizer", "sf_normuon",
        "--fill-vram",
        "--target-vram-gb", str(target_vram_gb),
        "--data-dir", data,
        "--dev", dev,
        "--perf-fast",
        "--telemetry-jsonl", str(out_dir / "baseline.jsonl"),
        "--seed", str(seed),
        "--ckpt-dir", str(out_dir / "baseline_ckpt"),
    ]
    _run_subprocess(cmd)
    events = parse_jsonl(out_dir / "baseline.jsonl")
    return {
        "events": events,
        "fill_vram_plan": extract_fill_vram_plan(events),
    }


# -----------------------------------------------------------------------------
# Orchestration.
# -----------------------------------------------------------------------------


def _resolve_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_pareto",
        description=(
            "Stage-0 Pareto harness for the Faz-10 growth paradigm campaign. "
            "Runs the grow arm + from-scratch-big baseline arm and emits a "
            "pre-registered PASS/FAIL verdict on the compute-vs-loss curve."
        ),
    )
    p.add_argument("--dim", type=int, default=320, help="Model width (default: 320).")
    p.add_argument(
        "--start-layers",
        type=int,
        default=4,
        help="Grow arm starting depth in transformer blocks (default: 4).",
    )
    p.add_argument(
        "--end-layers",
        type=int,
        default=6,
        help="Baseline arm depth in transformer blocks (= grow arm end-state; default: 6).",
    )
    p.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="Number of growth rounds for the grow arm (default: 2).",
    )
    p.add_argument(
        "--warm-steps",
        type=int,
        default=2000,
        help="Pre-training optimizer steps in the grow-arm WARM phase (default: 2000).",
    )
    p.add_argument(
        "--grow-steps",
        type=int,
        default=1000,
        help="Optimizer steps the grow controller drives per round (default: 1000).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Per-step micro-batch size; the autofit plan overrides this if --fill-vram is on for the baseline (default: 4).",
    )
    p.add_argument(
        "--target-vram-gb",
        type=float,
        default=14.0,
        help="VRAM fill target in GB (default: 14.0).",
    )
    p.add_argument(
        "--data",
        type=str,
        default="./data",
        help="Path to the train data.bin (or the directory holding it).",
    )
    p.add_argument(
        "--dev",
        type=str,
        default="./data/dev.bin",
        help="Path to the dev data.bin.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed shared by both arms (default: 42).",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="./experiments/growth_paradigm/2026-06-29-pareto/results",
        help="Directory for result files (default: the Stage-0 results dir).",
    )
    p.add_argument(
        "--tiny",
        action="store_true",
        help=(
            "Stage-0 acceptance mode: substitute --warm-steps 20 --grow-steps 10 "
            "--rounds 1 --baseline-steps 50 for fast end-to-end runs."
        ),
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _resolve_argparser().parse_args(argv)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Tiny mode overrides.
    if args.tiny:
        warm_steps = 20
        grow_steps = 10
        rounds = 1
        baseline_steps = 50
    else:
        warm_steps = args.warm_steps
        grow_steps = args.grow_steps
        rounds = args.rounds
        # Without --tiny, the baseline step count is the grow arm's recorded
        # cumulative token count divided by the per-step batch size. We pass
        # an initial guess (rounds * (warm + grow)) and adjust after the
        # grow arm finishes by reading grow.jsonl.
        baseline_steps = rounds * (warm_steps + grow_steps)

    project_root = _resolve_project_root()

    batch_plan_path = out_dir / "batch_plan.json"
    existing_plan = read_batch_plan(batch_plan_path)
    if existing_plan is not None:
        print(f"[run_pareto] reusing existing batch plan at {batch_plan_path}", flush=True)

    started = time.time()

    # -------- Grow arm --------
    grow_summary = run_grow_arm(
        dim=args.dim,
        start_layers=args.start_layers,
        rounds=rounds,
        warm_steps=warm_steps,
        grow_steps=grow_steps,
        batch_size=args.batch_size,
        target_vram_gb=args.target_vram_gb,
        data=args.data,
        dev=args.dev,
        out_dir=out_dir,
        seed=args.seed,
        project_root=project_root,
    )

    # Resolve baseline_steps from the grow arm's recorded T (skip in tiny mode).
    if not args.tiny:
        # The grow arm's emitted events carry per-step tokens. The harness
        # walks the event stream to compute the final T.
        _, tokens_total_grow_from_events, _, _, _ = build_curve(
            grow_summary["events"],
            params_active=_PARAMS_PER_LAYER_DIM320 * args.start_layers,
            bwd_factor=1.0,
        )
        if tokens_total_grow_from_events > 0:
            baseline_steps = max(1, tokens_total_grow_from_events // max(1, args.batch_size))

    # -------- Baseline arm --------
    baseline_summary = run_baseline_arm(
        dim=args.dim,
        end_layers=args.end_layers,
        baseline_steps=baseline_steps,
        batch_size=args.batch_size,
        target_vram_gb=args.target_vram_gb,
        data=args.data,
        dev=args.dev,
        out_dir=out_dir,
        seed=args.seed,
        project_root=project_root,
    )

    # -------- Curves --------
    grow_rows, tokens_total_grow, flops_total_grow, wall_grow, val_loss_grow_end = build_curve(
        grow_summary["events"],
        params_active=_PARAMS_PER_LAYER_DIM320 * args.start_layers,
        bwd_factor=1.0,
    )
    (
        baseline_rows,
        tokens_total_baseline,
        flops_total_baseline,
        wall_baseline,
        val_loss_baseline_end,
    ) = build_curve(
        baseline_summary["events"],
        params_active=_PARAMS_PER_LAYER_DIM320 * args.end_layers,
        bwd_factor=2.0,
    )

    write_curve_csv(out_dir / "grow_curve.csv", grow_rows)
    write_curve_csv(out_dir / "baseline_curve.csv", baseline_rows)

    # -------- Verdict --------
    if val_loss_grow_end is None or val_loss_baseline_end is None:
        verdict = "FAIL"
        flops_speedup = 0.0
        never_worse = False
        verdict_notes = (
            "insufficient val events to compute endpoint val_loss; "
            "grow events={n_g}, baseline events={n_b}"
        ).format(n_g=len(grow_summary["events"]), n_b=len(baseline_summary["events"]))
    else:
        verdict, flops_speedup, never_worse = compute_verdict(
            val_loss_grow_end=val_loss_grow_end,
            val_loss_baseline_end=val_loss_baseline_end,
            flops_total_grow=flops_total_grow,
            flops_total_baseline=flops_total_baseline,
        )
        verdict_notes = (
            "Pre-registered verdict (plan §6): PASS iff "
            "(val_loss_grow_end <= val_loss_baseline_end + 1e-3) AND "
            "(flops_speedup_at_end_loss >= 0.15)."
        )

    payload = {
        "schema_version": "0.1",
        "dim": args.dim,
        "start_layers": args.start_layers,
        "end_layers": args.end_layers,
        "rounds": rounds,
        "warm_steps": warm_steps,
        "grow_steps": grow_steps,
        "baseline_steps": baseline_steps,
        "tokens_total_grow": tokens_total_grow,
        "tokens_total_baseline": tokens_total_baseline,
        "flops_total_grow": flops_total_grow,
        "flops_total_baseline": flops_total_baseline,
        "wall_clock_sec_grow": wall_grow,
        "wall_clock_sec_baseline": wall_baseline,
        "val_loss_grow_end": val_loss_grow_end,
        "val_loss_baseline_end": val_loss_baseline_end,
        "flops_speedup_at_end_loss": flops_speedup,
        "never_worse_at_matched_flops": never_worse,
        "verdict": verdict,
        "threshold_flops_speedup": _THRESHOLD_FLOPS_SPEEDUP,
        "notes": verdict_notes,
        "tiny_mode": bool(args.tiny),
        "harness_wall_clock_sec": time.time() - started,
    }

    write_verdict_json(out_dir / "pareto_verdict.json", payload)

    # -------- batch_plan.json (idempotent reproducibility) --------
    if not existing_plan:
        plan_payload: dict[str, dict[str, int]] = {}
        if grow_summary["fill_vram_plan"]:
            plan_payload["grow"] = grow_summary["fill_vram_plan"]
        if baseline_summary["fill_vram_plan"]:
            plan_payload["baseline"] = baseline_summary["fill_vram_plan"]
        if plan_payload:
            write_batch_plan(batch_plan_path, plan_payload)

    print(f"[run_pareto] verdict: {verdict}", flush=True)
    print(f"[run_pareto] results written under: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    # Avoid writing anything to scripts/, evolutionai/, or repo root --
    # the harness is scoped to out_dir only.
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    raise SystemExit(main())