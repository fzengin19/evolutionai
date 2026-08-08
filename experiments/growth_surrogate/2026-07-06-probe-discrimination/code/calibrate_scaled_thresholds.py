#!/usr/bin/env python3
"""Manually calibrate objective thresholds for one trained numeric scale.

The command is resumable: each completed control/reasonable probe is fsync'd to
the scale-specific calibration JSONL. Calibration runs only after every catalog
candidate has durable telemetry. No training starts unless ``--execute`` is set.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

for _path in (
    str(Path(__file__).resolve().parents[4]),
    str(Path(__file__).resolve().parent),
):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import log as L  # noqa: E402
import metrics as M  # noqa: E402
import reference_assets as RA  # noqa: E402
import scale_profile as SPR  # noqa: E402
from base_loader import resolve_base_ckpt  # noqa: E402
from legos import all_candidates  # noqa: E402
from phase1_gonogo import (  # noqa: E402
    RESULTS,
    _evaluate,
    _mamba2_fused_preflight,
    _sha256,
)
from probe import CPU_PROBE_BATCH, resolve_perf_fast  # noqa: E402
from train_scaled_base import scaled_spec  # noqa: E402

CALIBRATION_SCHEMA_VERSION = "scale_threshold_calibration_v2"


def artifact_paths(
    scale_profile, n_steps: int, *, checkpoint_sha: str | None = None
) -> tuple[Path, Path]:
    root = RESULTS / scale_profile.scale_path_id
    if checkpoint_sha is None:
        # Preserve the shipped bare-base artifact path exactly.
        stem = f"threshold_calibration_v2_N{int(n_steps)}"
    else:
        # A grown checkpoint is a distinct calibration population. Include
        # its complete content hash in both durable artifact paths so a grown
        # run cannot reuse or overwrite the bare calibration files.
        stem = f"threshold_calibration_grown_{checkpoint_sha}_N{int(n_steps)}"
    return root / f"{stem}.jsonl", root / f"{stem}.json"


def _read_rows(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise
        rows[str(row["candidate_name"])] = row
    return rows


def _validate_row(row: dict, candidate, *, n_steps: int, checkpoint_sha: str) -> None:
    """Reject stale or partial telemetry before it can calibrate a threshold."""
    if row.get("calibration_schema_version") != CALIBRATION_SCHEMA_VERSION:
        raise ValueError("calibration telemetry has an obsolete or missing schema version")
    if row.get("base_ckpt_sha256") != checkpoint_sha:
        raise ValueError("calibration telemetry belongs to a different base checkpoint")
    if row.get("candidate_name") != candidate.name or row.get("N") != int(n_steps):
        raise ValueError("calibration telemetry does not match the requested candidate or horizon")
    probe = row.get("probe", {})
    if candidate.pathology == "construct_fail":
        if probe.get("construct_error") is None:
            raise ValueError("construct-fail control did not record its construct failure")
        return
    required_series = ("crn_base_loss_series", "crn_grown_loss_series",
                       "crn_delta_series", "island_grad_rms_series")
    if any(len(probe.get(key, ())) != int(n_steps) for key in required_series):
        raise ValueError("calibration probe has incomplete requested-horizon telemetry")
    if candidate.pathology == "dead_island":
        if (probe.get("probe_status") != "expected_dead_island"
                or probe.get("steps_completed") != 0
                or any(value is not None for value in probe["island_grad_rms_series"])):
            raise ValueError("dead-island control was not recorded as an explicit zero-update control")
        return
    if probe.get("probe_status") != "completed" or probe.get("steps_completed") != int(n_steps):
        raise ValueError("calibration probe did not complete every requested training step")


def _dump_artifact(path: Path, thresholds: M.RuleThresholds, *, profile, ckpt: Path,
                   checkpoint_sha: str, n_steps: int, telemetry_path: Path) -> None:
    """Write threshold values plus the immutable provenance campaign must verify."""
    payload = json.loads(json.dumps(thresholds.__dict__))
    payload["calibration"] = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "qualified": True,
        "scale": profile.scale,
        "scale_path_id": profile.scale_path_id,
        "base_checkpoint": str(ckpt),
        "base_ckpt_sha256": checkpoint_sha,
        "N": int(n_steps),
        "telemetry_path": str(telemetry_path),
        "telemetry_sha256": _sha256(telemetry_path),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan or manually execute per-scale threshold calibration.")
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--n-steps", type=int, default=50)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--base-ckpt-dir", default=None)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--grown-base-ckpt",
        default=None,
        help="DEPTH-2 OPT-IN. Path to a grown-base checkpoint written by "
        "``grown_base_builder.build_grown_base`` (a base + committed lego). When "
        "supplied, calibration is keyed to the GROWN checkpoint's sha256 (a grown "
        "base is a different base -> its own calibration artifact, never the bare "
        "base's -- DEPTH2_PART2_SPEC item 5). DEFAULT: None -- bare-base path "
        "BYTE-IDENTICAL to the pre-Depth-2 calibrator. Never set this on a "
        "production campaign until a deliberate depth-2 restart is approved.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    profile, spec = scaled_spec(args.scale)
    grown_checkpoint_sha = (
        _sha256(Path(args.grown_base_ckpt))
        if args.grown_base_ckpt is not None
        else None
    )
    telemetry_path, thresholds_path = artifact_paths(
        profile, args.n_steps, checkpoint_sha=grown_checkpoint_sha
    )
    # Bare path (no grown_base_ckpt): resolve the base ckpt from the standard
    # scale-specific directory -- BYTE-IDENTICAL to today's flow.
    # Grown path: skip the bare-base directory resolution; the resolver returns
    # the grown ckpt + a load_grown_base-backed loader. The bare-base directory
    # is NEVER read in this mode (DEPTH2_PART2_SPEC item 2: regression-free
    # bare path).
    if args.grown_base_ckpt is None:
        ckpt_dir = (
            Path(args.base_ckpt_dir)
            if args.base_ckpt_dir is not None
            else (
                RA.resolve_reference_checkpoint().parent
                if SPR.is_reference(profile.scale)
                else Path(f"runs/base/{profile.scale_path_id}/checkpoints")
            )
        )
    else:
        ckpt_dir = None  # unused on the grown path; the resolver picks the ckpt

    print(f"# scale={profile.scale} path={profile.scale_path_id}")
    if ckpt_dir is not None:
        print(f"# checkpoints={ckpt_dir}")
    else:
        print(f"# grown_base_ckpt={args.grown_base_ckpt}")
    print(f"# telemetry={telemetry_path}")
    print(f"# thresholds={thresholds_path}")
    if not args.execute:
        print("# PLAN ONLY: pass --execute to run calibration probes.")
        return 0

    if args.device == "cuda":
        error = _mamba2_fused_preflight()
        if error is not None:
            print(f"calibrate_scaled_thresholds: {error}", file=sys.stderr)
            return 5

    # Resolve the bare checkpoint through today's direct path. The grown
    # opt-in uses the resolver and a load_grown_base-backed loader.
    net_loader = None
    if args.grown_base_ckpt is None:
        bare_ckpt = resolve_base_ckpt(ckpt_dir)
        ckpt = bare_ckpt
        checkpoint_sha = _sha256(ckpt)
    else:
        from grown_base_source import resolve_probe_base

        net_loader, ckpt, checkpoint_sha, _source = resolve_probe_base(
            spec=spec, grown_base_ckpt=args.grown_base_ckpt, device=args.device,
        )
        if checkpoint_sha != grown_checkpoint_sha:
            telemetry_path, thresholds_path = artifact_paths(
                profile, args.n_steps, checkpoint_sha=checkpoint_sha
            )
    batch = (SPR.probe_micro_batch_for(profile.scale)
             if args.device == "cuda" else CPU_PROBE_BATCH)
    perf_fast = resolve_perf_fast(args.device, spec)
    rows = _read_rows(telemetry_path)
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)

    for candidate in all_candidates():
        if candidate.name in rows:
            row = rows[candidate.name]
            _validate_row(row, candidate, n_steps=int(args.n_steps),
                          checkpoint_sha=checkpoint_sha)
            continue
        if net_loader is None:
            telemetry, _extra = _evaluate(
                candidate,
                ckpt,
                int(args.n_steps),
                spec,
                args.device,
                batch,
            )
        else:
            telemetry, _extra = _evaluate(
                candidate,
                ckpt,
                int(args.n_steps),
                spec,
                args.device,
                batch,
                net_loader=net_loader,
            )
        row = {
            "calibration_schema_version": CALIBRATION_SCHEMA_VERSION,
            "scale": profile.scale,
            "scale_path_id": profile.scale_path_id,
            "base_checkpoint": str(ckpt),
            "base_ckpt_sha256": checkpoint_sha,
            "candidate_name": candidate.name,
            "candidate_kind": candidate.kind,
            "pathology": candidate.pathology,
            "N": int(args.n_steps),
            "device": args.device,
            "batch_size": batch,
            "perf_fast": perf_fast,
            "probe": telemetry,
        }
        _validate_row(row, candidate, n_steps=int(args.n_steps), checkpoint_sha=checkpoint_sha)
        L.append_row(telemetry_path, row)
        rows[candidate.name] = row
        print(f"  {candidate.kind:<12} {candidate.name}")

    controls = [row["probe"] for row in rows.values()
                if row["candidate_kind"] == "control_bad"]
    reasonable = [row["probe"] for row in rows.values()
                  if row["candidate_kind"] == "reasonable"]
    version = (
        f"{profile.scale_path_id}-calibration-{ckpt.stem}-N{int(args.n_steps)}")
    thresholds = M.calibrate_thresholds(
        controls,
        reasonable,
        version=version,
    )
    for candidate in all_candidates():
        row = rows[candidate.name]
        broken, _flags, _reason = M.objective_broken(row["probe"], thresholds)
        if candidate.kind == "reasonable" and broken:
            raise RuntimeError(f"calibration flags reasonable candidate {candidate.name}")
        if candidate.kind == "control_bad" and not broken:
            raise RuntimeError(f"calibration misses control candidate {candidate.name}")
    _dump_artifact(thresholds_path, thresholds, profile=profile, ckpt=ckpt,
                   checkpoint_sha=checkpoint_sha, n_steps=int(args.n_steps),
                   telemetry_path=telemetry_path)
    reloaded = M.RuleThresholds.load(thresholds_path)
    if reloaded != thresholds:
        raise RuntimeError("threshold calibration artifact failed round-trip")
    print(f"# calibrated thresholds -> {thresholds_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
