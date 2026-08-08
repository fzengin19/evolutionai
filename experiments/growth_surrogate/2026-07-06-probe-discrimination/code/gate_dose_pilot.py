"""Small, isolated gate-dose pilot for the scale-1 Lego probe.

The pilot reuses the real dock/freeze/optimizer/probe path but never writes the
main campaign dataset.  Candidate membership and the three gate policies are
fixed before any probe outcome is observed.
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for _path in (str(HERE), str(HERE.parents[4])):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import anchor_suite as AS  # noqa: E402
import autonomous_data_loop as ADL  # noqa: E402
import campaign_schema as CS  # noqa: E402
import log as L  # noqa: E402
import metrics as M  # noqa: E402
import scale_profile as SPR  # noqa: E402
from base_loader import resolve_base_ckpt  # noqa: E402
from gate_dose import (  # noqa: E402
    EXTENSION_HORIZONS,
    PILOT_POLICIES,
    PRIMARY_HORIZONS,
    GateDosePolicy,
    choose_fixed_candidates,
    parse_policy_ids,
    parse_pilot_horizons,
    policy_manifest,
)
from phase1_gonogo import _evaluate, _sha256  # noqa: E402
from probe import CPU_PROBE_BATCH, resolve_perf_fast  # noqa: E402


DEFAULT_HORIZONS = PRIMARY_HORIZONS
DEFAULT_COUNT = 12


def _parse_horizons(raw: str) -> tuple[int, ...]:
    return parse_pilot_horizons(raw)


def _strict_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False))
    os.replace(tmp, path)


def _candidate_record(candidate) -> dict:
    return {
        "candidate_id": str(candidate.candidate_id),
        "architecture_hash": str(candidate.architecture_hash),
        "metadata": dict(candidate.metadata),
        "lego_spec": dc.asdict(candidate.spec),
    }


def _is_nonfinite_series(values) -> bool:
    return any(isinstance(value, float) and not math.isfinite(value)
               for value in (values or []))


def _hard_stop_reason(tel: dict) -> str | None:
    if tel.get("construct_error") is not None:
        return "construct_fail"
    if tel.get("identity_pass") is False:
        return "identity_fail"
    probe = tel.get("probe") or tel
    if _is_nonfinite_series(probe.get("crn_grown_loss_series")):
        return "nonfinite_loss"
    if _is_nonfinite_series(probe.get("island_grad_rms_series")):
        return "nonfinite_gradient"
    return None


def _row(*, pilot_id: str, policy: GateDosePolicy, candidate, horizon: int,
         tel: dict, extra: dict, base_sha: str, base_ckpt: Path,
         anchor_observation: dict | None, hard_stop: str | None) -> dict:
    probe = tel.get("probe") or tel
    flags = {
        "construct_fail": tel.get("construct_error") is not None,
        "identity_fail": tel.get("identity_pass") is False,
        "gate_delta_fail": False,
        "diverge": hard_stop in {"nonfinite_loss", "nonfinite_gradient"},
        "dead_gradient": False,
        "loss_spike": False,
    }
    features = M.all_features(probe, broken=flags)
    effective_initial = (
        float(policy.gate_value) if policy.gate_value is not None else 1e-4
    )
    return {
        "pilot_id": pilot_id,
        "policy_id": policy.policy_id,
        "gate_override": policy.gate_value,
        "gate_initial_effective": effective_initial,
        "candidate_id": str(candidate.candidate_id),
        "architecture_hash": str(candidate.architecture_hash),
        "candidate_metadata": dict(candidate.metadata),
        "lego_spec": dc.asdict(candidate.spec),
        "N": int(horizon),
        "base_snapshot_id": extra.get("step"),
        "base_ckpt_path": str(base_ckpt),
        "base_ckpt_sha256": base_sha,
        "base_tokens": extra.get("consumed_tokens"),
        "generator_seed": candidate.metadata.get("generator_seed"),
        "crn_seed": probe.get("crn_seed"),
        "probe": probe,
        "features": features,
        "anchor_observation": anchor_observation,
        "hard_stop_reason": hard_stop,
        "safety_flags": flags,
        "outcome": "hard_stopped" if hard_stop else "completed",
        "main_dataset_mutated": False,
    }


def _anchor_observation(anchor_ctx, candidate_losses, horizon: int) -> dict | None:
    if anchor_ctx is None:
        return None
    if candidate_losses is None:
        return AS.not_measured_diverged_observation(
            anchor_ctx.plan, int(horizon), reason="pilot candidate anchor score unavailable"
        )
    return AS.anchor_observation(
        anchor_ctx.plan,
        anchor_ctx.base_losses,
        candidate_losses,
        horizon=int(horizon),
        evaluated_at_stage=CS.stage_for_n(int(horizon)).name.lower(),
    )


def _existing_keys(path: Path) -> set[tuple[str, str, int]]:
    if not path.exists():
        return set()
    keys: set[tuple[str, str, int]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        keys.add((str(row["policy_id"]), str(row["candidate_id"]), int(row["N"])))
    return keys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--target-candidates", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--horizons", default="50,400")
    parser.add_argument(
        "--policies", default="current,gate_0p10,gate_0p20",
        help="comma-separated pre-registered policy ids (default: all three)",
    )
    parser.add_argument(
        "--fresh-cohort", action="store_true",
        help="run an outcome-blind cohort without the seed-matched parent pilot; "
             "valid only for N1000 and intended for current-policy confirmation",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--execute", action="store_true")
    return parser


def run(args: argparse.Namespace) -> int:
    horizons = _parse_horizons(args.horizons)
    policies = parse_policy_ids(args.policies)
    if int(args.target_candidates) <= 0:
        raise ValueError("--target-candidates must be > 0")
    if args.fresh_cohort and horizons != EXTENSION_HORIZONS:
        raise ValueError("--fresh-cohort is only valid with --horizons 1000")
    if args.fresh_cohort and tuple(p.policy_id for p in policies) != ("current",):
        raise ValueError("fresh N1000 confirmation requires --policies current")
    profile = SPR.resolve_scale(args.scale)
    spec, _cfg, generation, budget = ADL.resolve_generation(
        profile, target_candidates=int(args.target_candidates),
        max_attempts=max(int(args.target_candidates) * 10, 100), seed=int(args.seed),
    )
    candidates = {c.candidate_id: c for c in generation["accepted"]}
    selected_ids = choose_fixed_candidates(
        list(candidates.values()), count=int(args.target_candidates), seed=int(args.seed)
    )
    selected = [candidates[cid] for cid in selected_ids]
    base_pilot_id = f"gate_dose_{profile.scale_path_id}_seed{int(args.seed)}"
    is_extension = horizons == EXTENSION_HORIZONS and not args.fresh_cohort
    parent_manifest_path = (
        HERE.parent / "results" / profile.scale_path_id / "gate_dose_pilot"
        / base_pilot_id / "manifest.json"
    )
    parent_manifest = None
    if is_extension:
        if not parent_manifest_path.exists():
            raise FileNotFoundError(
                f"N1000 extension requires the completed parent manifest: "
                f"{parent_manifest_path}"
            )
        parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
        if parent_manifest.get("status") != "complete":
            raise ValueError("N1000 extension requires a complete N50/N400 parent pilot")
        if list(parent_manifest.get("candidate_ids", ())) != selected_ids:
            raise ValueError("extension candidate membership differs from parent pilot")
    if args.fresh_cohort:
        pilot_id = f"{base_pilot_id}_n1000_fresh_current"
    elif is_extension:
        pilot_id = f"{base_pilot_id}_n1000_extension"
    else:
        pilot_id = base_pilot_id
    output_dir = args.output_dir or (
        HERE.parent / "results" / profile.scale_path_id / "gate_dose_pilot" / pilot_id
    )
    observations_path = output_dir / "observations.jsonl"
    manifest_path = output_dir / "manifest.json"
    manifest = policy_manifest(
        pilot_id=pilot_id, seed=int(args.seed), candidate_ids=selected_ids,
        horizons=horizons, policies=policies,
    )
    manifest.update({
        "scale": profile.scale,
        "scale_path_id": profile.scale_path_id,
        "candidate_records": [_candidate_record(candidate) for candidate in selected],
        "generator_version": generation["accepted"][0].metadata.get("generator_version")
        if generation["accepted"] else None,
        "budget": budget,
        "observation_path": str(observations_path),
    })
    if parent_manifest is not None:
        manifest.update({
            "parent_pilot_id": parent_manifest.get("pilot_id"),
            "parent_manifest_path": str(parent_manifest_path),
            "extension_type": "n1000_only",
        })
    if args.fresh_cohort:
        manifest.update({
            "cohort_type": "fresh_outcome_blind",
            "parent_pilot_id": None,
            "fresh_cohort": True,
            "selection_before_outcomes": True,
        })
    _strict_write(manifest_path, manifest)
    print(f"# pilot={pilot_id} scale_path={profile.scale_path_id}")
    print(f"# candidates={len(selected)} policies={[p.policy_id for p in policies]}")
    print(f"# horizons={list(horizons)} output={output_dir}")
    print(f"# main_dataset_mutated=False")
    if not args.execute:
        print("# PLAN ONLY: pass --execute to run the isolated pilot.")
        return 0

    if args.device == "cuda":
        preflight_error = ADL._mamba2_fused_preflight()
        if preflight_error is not None:
            raise RuntimeError(preflight_error)
    perf_fast = resolve_perf_fast(args.device, spec)
    batch_size = int(args.batch_size or (
        SPR.probe_micro_batch_for(profile.scale)
        if args.device == "cuda" else CPU_PROBE_BATCH
    ))
    parent_ckpt = None
    parent_sha = None
    if parent_manifest is not None:
        parent_ckpt = Path(str(parent_manifest.get("base_ckpt_path")))
        parent_sha = str(parent_manifest.get("base_ckpt_sha256"))
        if not parent_ckpt.exists():
            raise FileNotFoundError(f"parent base checkpoint is missing: {parent_ckpt}")
    ckpt = args.checkpoint or parent_ckpt or resolve_base_ckpt(
        ADL._resolve_ckpt_dir(profile, None)
    )
    ckpt = Path(ckpt)
    base_sha = _sha256(ckpt)
    if parent_sha is not None and base_sha != parent_sha:
        raise ValueError(
            "N1000 extension checkpoint SHA differs from the parent pilot: "
            f"parent={parent_sha} current={base_sha}"
        )
    anchor_ctx = ADL._setup_anchor_ctx(
        ckpt, spec, base_sha, profile, device=args.device, perf_fast=perf_fast,
    )
    if anchor_ctx is None:
        raise RuntimeError("pilot requires the existing fixed-anchor suite")
    manifest.update({
        "base_ckpt_path": str(ckpt),
        "base_ckpt_sha256": base_sha,
        "batch_size": batch_size,
        "device": args.device,
        "perf_fast": bool(perf_fast),
    })
    _strict_write(manifest_path, manifest)
    done = _existing_keys(observations_path)
    total = len(selected) * len(policies) * len(horizons)
    completed = 0
    started = time.perf_counter()
    for policy in policies:
        for candidate in selected:
            for horizon in horizons:
                key = (policy.policy_id, str(candidate.candidate_id), int(horizon))
                if key in done:
                    completed += 1
                    continue
                print(f"# run {completed + 1}/{total} policy={policy.policy_id} "
                      f"candidate={candidate.candidate_id} N={horizon}")
                tel: dict = {}
                extra: dict = {}
                hard_stop = None
                try:
                    wrapped = type("PilotCandidate", (), {
                        "name": candidate.candidate_id,
                        "spec": candidate.spec,
                        "pathology": None,
                    })()
                    tel, extra = _evaluate(
                        wrapped, ckpt, int(horizon), spec, args.device, batch_size,
                        anchor_scorer=lambda net: ADL._score_net_over_anchors(
                            net, anchor_ctx, tolerant=True),
                        gate_policy=policy,
                        measure_output_contribution=True,
                    )
                    hard_stop = _hard_stop_reason(tel)
                except torch.cuda.OutOfMemoryError:
                    hard_stop = "oom"
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                row = _row(
                    pilot_id=pilot_id, policy=policy, candidate=candidate,
                    horizon=int(horizon), tel=tel, extra=extra, base_sha=base_sha,
                    base_ckpt=ckpt,
                    anchor_observation=_anchor_observation(
                        anchor_ctx, tel.get("anchor_candidate_losses"), int(horizon)
                    ) if tel else None,
                    hard_stop=hard_stop,
                )
                L.append_row(observations_path, row)
                completed += 1
    elapsed = time.perf_counter() - started
    manifest.update({
        "completed_cells": completed,
        "total_cells": total,
        "elapsed_seconds": elapsed,
        "status": "complete" if completed == total else "partial",
    })
    _strict_write(manifest_path, manifest)
    print(f"# done cells={completed}/{total} elapsed_s={elapsed:.1f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
