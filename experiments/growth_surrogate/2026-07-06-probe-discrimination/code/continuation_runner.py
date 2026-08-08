"""Run a frozen N1000 cohort to N3000 from resumable checkpoints.

This lane writes a separate continuation dataset. It never mutates the source
dataset and refuses legacy full-model checkpoints that cannot resume exactly.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

_CODE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CODE_DIR.parents[3]
for _path in (str(_REPO_ROOT), str(_CODE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import campaign_schema as CS
import log as L
import metrics as M
import phase1_gonogo as PG
from continuation import (
    CONTINUATION_HORIZON,
    ContinuationSelection,
    select_continuation_cohort,
)
from legos import Candidate
from scale_profile import resolve_scale

from train_scaled_base import scaled_spec
from evolutionai.core.interfaces.lego import LegoSpec


PROTOCOL_ID = "n1000_to_n3000_continuation_v1"


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _row_digest(row: dict[str, Any]) -> str:
    raw = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _candidate_from_row(row: dict[str, Any]) -> Candidate:
    raw = row.get("lego_spec")
    if not isinstance(raw, dict) or not isinstance(raw.get("layers"), list):
        raise ValueError(f"candidate {row.get('candidate_id')} has no reconstructible lego_spec")
    spec = LegoSpec(
        name=str(raw.get("name") or row["candidate_id"]),
        layers=tuple(dict(layer) for layer in raw["layers"]),
        hyper_ports=tuple(int(port) for port in (raw.get("hyper_ports") or ())),
        gate_type=str(raw.get("gate_type") or "plastic"),
    )
    return Candidate(str(row["candidate_id"]), "reasonable", spec)


def _is_resumable(path: Path) -> bool:
    try:
        envelope = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001 - status is recorded by the caller
        return False
    payload = envelope.get("payload") if isinstance(envelope, dict) else None
    sampler_state = payload.get("sampler_state") if isinstance(payload, dict) else None
    return (
        isinstance(payload, dict)
        and int(payload.get("format_version", -1)) == 1
        and int(payload.get("step", -1)) >= 0
        and isinstance(payload.get("model_state"), dict)
        and isinstance(payload.get("optimizer_state"), dict)
        and (sampler_state is None or isinstance(sampler_state, dict))
        and isinstance(payload.get("loop_rng_state"), dict)
        and isinstance(payload.get("process_rng_state"), dict)
        and isinstance(payload.get("metadata"), dict)
    )


def build_continuation_row(
    source: dict[str, Any],
    tel: dict[str, Any],
    selection: ContinuationSelection,
    *,
    threshold: M.RuleThresholds,
    cohort_size: int,
) -> dict[str, Any]:
    broken, flags, reason = M.objective_broken(tel, threshold)
    hard_broken, quarantined = M.classify_broken(flags)
    out = copy.deepcopy(source)
    out["N"] = int(selection.horizon)
    out["tier"] = None
    out["probe"] = tel
    out["features"] = M.all_features(tel, broken=flags)
    out["cost"] = tel.get("cost")
    out["broken"] = flags
    out["objective_broken"] = bool(broken)
    out["hard_broken"] = bool(hard_broken)
    out["quarantined"] = bool(quarantined)
    out["recovery"] = M.recovery_criterion(tel, threshold, flags)
    out["outcome"] = "loser_objective" if hard_broken else (
        "quarantined_shock" if quarantined else "continued"
    )
    out["continuation_context"] = {
        "protocol_id": PROTOCOL_ID,
        "source_horizon": int(selection.source_horizon),
        "source_row_sha256": _row_digest(source),
        "stratum": selection.stratum,
        "inclusion_probability": float(selection.inclusion_probability),
        "source_checkpoint": source.get("probe", {}).get("checkpoint_path"),
    }
    out["promoted_to_next_tier"] = None
    out["promotion_reason"] = None
    return CS.enrich_row(
        out,
        selection_policy_id=PROTOCOL_ID,
        candidate_pool_size=int(cohort_size),
        source_quota=int(cohort_size),
        selection_reason=CS.SelectionReason.CONTINUATION_COHORT,
        selected_for_horizon=CONTINUATION_HORIZON,
        eligible_pool_size=int(cohort_size),
        selection_probability=float(selection.inclusion_probability),
        probability_origin="frozen_n1000_stratum_design",
        decision_input_horizon=int(selection.source_horizon),
        anchor_observation=CS.not_scheduled_anchor_observation(CONTINUATION_HORIZON),
    )


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def run(
    *,
    input_dataset: Path,
    output_dataset: Path,
    manifest_path: Path,
    fraction: float,
    seed: int,
    scale: float,
    horizon: int = CONTINUATION_HORIZON,
    device: str = "cpu",
    execute: bool = False,
    thresholds_path: Path | None = None,
) -> int:
    if int(horizon) != CONTINUATION_HORIZON:
        raise ValueError("this protocol version only supports target horizon N3000")
    if execute and thresholds_path is None:
        raise ValueError("real continuation requires a qualified thresholds artifact")
    rows = _read_rows(input_dataset)
    n1000 = [row for row in rows if int(row.get("N", -1)) == 1_000]
    selections = select_continuation_cohort(n1000, fraction=fraction, seed=seed)
    by_id = {str(row.get("candidate_id")): row for row in n1000}
    profile = resolve_scale(scale)
    _, spec = scaled_spec(scale)
    threshold = M.RuleThresholds.load(thresholds_path) if thresholds_path else M.RuleThresholds()
    output_dataset.parent.mkdir(parents=True, exist_ok=True)
    # Idempotent resume: a candidate already written to the output dataset is
    # NEVER re-run. This lets a wider fraction (e.g. 1.0) top up an earlier
    # narrower pass (e.g. 0.5) -- only the not-yet-continued candidates run,
    # instead of re-continuing the whole cohort and appending duplicate rows.
    already_done: set[str] = set()
    if output_dataset.is_file():
        for prior in _read_rows(output_dataset):
            already_done.add(str(prior.get("candidate_id")))
    records: list[dict[str, Any]] = []
    statuses: dict[str, str] = {}

    for selection in selections:
        if selection.candidate_id in already_done:
            statuses[selection.candidate_id] = "already_done"
            continue
        source = by_id[selection.candidate_id]
        source_ckpt = Path(str(source.get("probe", {}).get("checkpoint_path", "")))
        if not source_ckpt.is_file() or not _is_resumable(source_ckpt):
            statuses[selection.candidate_id] = "not_resumable_legacy_or_missing"
            continue
        if not execute:
            statuses[selection.candidate_id] = "planned"
            continue
        candidate = _candidate_from_row(source)
        batch = int(source.get("batch_plan", {}).get("micro_batch", 1))
        output_ckpt = (
            output_dataset.parent
            / "n3000_checkpoints"
            / f"gen{int(source.get('generation_id', 0))}"
            / f"{selection.candidate_id}.pt"
        )
        tel, _extra = PG._evaluate(  # noqa: SLF001 - experiment-lane composition
            candidate,
            Path(str(source["base_ckpt_path"])),
            CONTINUATION_HORIZON,
            spec,
            device,
            batch,
            checkpoint_path=output_ckpt,
            resume_checkpoint_path=source_ckpt,
        )
        record = build_continuation_row(
            source, tel, selection, threshold=threshold, cohort_size=len(selections)
        )
        valid, reason = CS.validate_row(record)
        if not valid:
            raise ValueError(f"continuation row {selection.candidate_id} invalid: {reason}")
        L.append_row(output_dataset, record)
        records.append(record)
        statuses[selection.candidate_id] = "completed"

    _write_manifest(manifest_path, {
        "protocol_id": PROTOCOL_ID,
        "scale": float(scale),
        "scale_path_id": profile.scale_path_id,
        "source_dataset": str(input_dataset),
        "output_dataset": str(output_dataset),
        "seed": int(seed),
        "fraction": float(fraction),
        "source_n1000_rows": len(n1000),
        "selected_rows": len(selections),
        "written_rows": len(records),
        "execute": bool(execute),
        "statuses": statuses,
        "selections": [selection.__dict__ for selection in selections],
    })
    print(json.dumps({"selected": len(selections), "written": len(records), "statuses": statuses}, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dataset", type=Path, required=True)
    parser.add_argument("--output-dataset", type=Path, required=True)
    parser.add_argument("--manifest", dest="manifest_path", type=Path, required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--horizon", type=int, default=CONTINUATION_HORIZON)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--thresholds-path", type=Path, default=None)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    return run(**vars(args))


if __name__ == "__main__":
    raise SystemExit(main())
