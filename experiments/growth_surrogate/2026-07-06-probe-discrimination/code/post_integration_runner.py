"""Paired post-integration outcome collection for the growth predictor.

The runner is deliberately a separate lane from the probe ladder. It consumes
an already frozen protocol and eligible deep-observation rows, then writes one
durable treatment/control outcome record per candidate. The treatment trains a
new growth island while the control continues the unchanged base for the same
update and token window. Both roles use the same checkpoint-defined validation
batches.

No outcome is used to choose candidates.  Safety-vetoed candidates remain in
the output as censored records, while infrastructure errors abort the campaign
so an OOM or data fault cannot be mislabeled as a scientific failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
for path in (str(HERE), str(REPO)):
    if path not in sys.path:
        sys.path.insert(0, path)

from base_loader import DEV_BIN_NAME, load_base  # noqa: E402
from causal_protocol import (  # noqa: E402
    FrozenCausalProtocol,
    validate_frozen_manifest,
)
from causal_splits import split_for_candidate  # noqa: E402
from paired_outcome_contract import build_pair_manifest, validate_pair_manifest  # noqa: E402
from probe import (  # noqa: E402
    CPU_PROBE_BATCH,
    DATA_DIR,
    TRAIN_BIN_NAME,
    _crn_loss,
    probe,
    resolve_perf_fast,
)
from resumable_probe_checkpoint import _load_envelope  # noqa: E402
from scale_profile import probe_micro_batch_for, resolve_scale  # noqa: E402
from train_scaled_base import scaled_spec  # noqa: E402

from evolutionai.config.base_run import BaseRunSpec  # noqa: E402
from evolutionai.core.interfaces.lego import LegoSpec  # noqa: E402
from evolutionai.data.corpus import MemmapCorpus  # noqa: E402
from evolutionai.training.checkpoint import AtomicCheckpointStore  # noqa: E402
from evolutionai.training.fixed_val_stream import FixedValStream  # noqa: E402
from evolutionai.training.grad_guard import NaNGuard  # noqa: E402
from evolutionai.training.loop import TrainLoopImpl  # noqa: E402
from evolutionai.training.losses import CrossEntropyLoss  # noqa: E402
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory  # noqa: E402

sys.path.insert(0, str(REPO))
from experiments.ab_harness.statistics import (  # noqa: E402
    paired_bootstrap_ci,
    paired_permutation_test,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"malformed source row at line {line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"source row at line {line_number} is not an object")
            rows.append(value)
    return rows


def _candidate_from_row(row: dict[str, Any]) -> Any:
    raw = row.get("lego_spec")
    if not isinstance(raw, dict) or not isinstance(raw.get("layers"), list):
        raise ValueError(f"candidate {row.get('candidate_id')} has no lego_spec")
    return type("Candidate", (), {
        "name": str(row["candidate_id"]),
        "kind": "reasonable",
        "pathology": None,
        "spec": LegoSpec(
            name=str(raw.get("name") or row["candidate_id"]),
            layers=tuple(dict(layer) for layer in raw["layers"]),
            hyper_ports=tuple(int(port) for port in (raw.get("hyper_ports") or ())),
            gate_type=str(raw.get("gate_type") or "plastic"),
        ),
    })()


def _load_protocol(path: Path) -> tuple[FrozenCausalProtocol, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    valid, reason = validate_frozen_manifest(payload)
    if not valid:
        raise ValueError(f"invalid frozen protocol: {reason}")
    raw = dict(payload["protocol"])
    protocol = FrozenCausalProtocol(
        **{key: value for key, value in raw.items() if key != "n3000_strata"},
        n3000_strata=tuple(tuple(item) for item in raw["n3000_strata"]),
    )
    return protocol, payload


def _fixed_validation(
    net: Any,
    *,
    val_stream: FixedValStream,
    device: str,
    spec: BaseRunSpec,
    batch_count: int,
) -> tuple[list[float], float]:
    perf_fast = resolve_perf_fast(device, spec)
    loss_fn = CrossEntropyLoss()
    corpus = val_stream._corpus  # fixed stream owns the read-only dev corpus
    losses: list[float] = []
    for index, (x_np, y_np) in enumerate(val_stream.batches()):
        if index >= int(batch_count):
            break
        x = torch.as_tensor(x_np, device=device, dtype=torch.long)
        y = torch.as_tensor(y_np, device=device, dtype=torch.long)
        value = _crn_loss(net, x, y, mask=None, perf_fast=perf_fast, loss_fn=loss_fn)
        if not math.isfinite(float(value)):
            raise FloatingPointError(f"non-finite validation loss at batch {index}")
        losses.append(float(value))
    if len(losses) != int(batch_count):
        raise ValueError(
            f"fixed validation stream has {len(losses)} batches, expected {batch_count}"
        )
    return losses, float(sum(losses) / len(losses))


def _atomic_append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _existing_ids(path: Path, *, protocol_hash: str, scale_path_id: str) -> set[str]:
    if not path.is_file():
        return set()
    ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if str(record.get("protocol_hash")) != str(protocol_hash):
                    raise ValueError("existing outcome file belongs to another protocol")
                if str(record.get("scale_path_id")) != str(scale_path_id):
                    raise ValueError("existing outcome file belongs to another scale")
                ids.add(str(record["candidate_id"]))
    return ids


def _source_sha(row: dict[str, Any]) -> str:
    raw = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _select_source_rows(
    rows: list[dict[str, Any]], *, min_horizon: int
) -> dict[str, dict[str, Any]]:
    """Select each eligible candidate once, preferring its deepest observation."""
    by_candidate: dict[str, dict[str, Any]] = {}
    for row in rows:
        horizon = int(row.get("N", -1))
        if horizon < int(min_horizon):
            continue
        candidate_id = str(row.get("candidate_id"))
        current = by_candidate.get(candidate_id)
        if current is None or horizon > int(current["N"]):
            by_candidate[candidate_id] = row
    return by_candidate


def _train_continued_base(
    *,
    base_ckpt: Path,
    spec: BaseRunSpec,
    device: str,
    batch_size: int,
    steps: int,
) -> tuple[Any, dict[str, Any]]:
    """Continue the unchanged base for the treatment's token/update window."""
    net, _extra = load_base(base_ckpt, spec, device=device)
    optimizer = SFNorMuonFactory(warmup=int(spec.warmup_steps)).build(
        net,
        lr=float(spec.lr),
        new_params=None,
        weight_decay=float(spec.weight_decay),
    )
    AtomicCheckpointStore().load(
        path=base_ckpt,
        net=net,
        optim=optimizer,
        scaler=None,
    )
    corpus = MemmapCorpus(DATA_DIR / TRAIN_BIN_NAME, vocab_size=int(spec.vocab_size))
    corpus.set_seq_len(int(spec.seq_len))
    corpus.batch_size = int(batch_size)
    loop = TrainLoopImpl(
        net=net,
        corpus=corpus,
        optimizer=optimizer,
        schedule=None,
        loss_fn=CrossEntropyLoss(),
        grad_guard=NaNGuard(),
        device=device,
        island_start_idx=-1,
        perf_fast=resolve_perf_fast(device, spec),
        checkpoint_blocks=True,
    )
    closing_loss = None
    for step in range(int(steps)):
        segment = loop.run_segment(steps=1)
        if int(segment.steps_used) != 1:
            raise RuntimeError(
                f"continued-base control step {step} did not complete"
            )
        closing_loss = float(segment.closing_loss)
    return net, {
        "steps": int(steps),
        "batch_size": int(batch_size),
        "closing_loss": closing_loss,
        "trainable_param_count": int(sum(p.numel() for p in net.parameters())),
    }


def _control_cache_key(
    *, base_sha: str, protocol_hash: str, protocol: FrozenCausalProtocol,
    batch_size: int, device: str,
) -> str:
    """Identity of the control arm. The continued-base control is CANDIDATE-
    INDEPENDENT: it only continues the unchanged base for a fixed step budget
    and scores it on the fixed val stream. Two pairs with the same base ckpt,
    protocol, batch size and device therefore produce the SAME control loss
    vector -- so it is keyed by exactly those fields and computed once. The
    caller's ``protocol_hash`` (the SAME hash stamped on every pair record) is
    used verbatim, so any protocol change misses the cache."""
    return _digest({
        "base_ckpt_sha256": str(base_sha),
        "protocol_hash": str(protocol_hash),
        "control_mode": str(protocol.control_mode),
        "control_training_steps": int(protocol.control_training_steps),
        "evaluation_batch_count": int(protocol.evaluation_batch_count),
        "evaluation_stream_id": str(protocol.evaluation_stream_id),
        "batch_size": int(batch_size),
        "device": str(device),
    })


def _control_outcome(
    *,
    base_ckpt: Path,
    base_sha: str,
    protocol_hash: str,
    spec: BaseRunSpec,
    device: str,
    batch_size: int,
    protocol: FrozenCausalProtocol,
    val_corpus: MemmapCorpus,
    val_payload: Any,
    cache_dir: Path,
) -> tuple[list[float], float, dict[str, Any]]:
    """Return ``(control_losses, control_mean, control_training)`` for the
    continued-base control, computing it ONCE and caching to ``cache_dir``.

    The control is identical for every candidate under a frozen protocol, so
    recomputing its 1000-step continuation per pair doubled the campaign
    wall-clock (measured: ~19 min/pair, ~half in this arm). The cache is keyed
    by ``_control_cache_key`` (base ckpt + protocol + budget), so a protocol or
    base change misses and recomputes -- it can never serve a stale control.
    The per-batch loss VECTOR is cached (not just the mean) so the downstream
    paired bootstrap keeps its CRN batch-for-batch pairing intact.
    """
    key = _control_cache_key(
        base_sha=base_sha, protocol_hash=protocol_hash, protocol=protocol,
        batch_size=batch_size, device=device,
    )
    cache_path = cache_dir / f"{key}.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return (
            [float(x) for x in cached["control_losses"]],
            float(cached["control_mean"]),
            dict(cached["control_training"]),
        )
    control_net, control_training = _train_continued_base(
        base_ckpt=base_ckpt,
        spec=spec,
        device=device,
        batch_size=batch_size,
        steps=int(protocol.control_training_steps),
    )
    control_stream = FixedValStream.from_payload(val_corpus, val_payload)
    control_losses, control_mean = _fixed_validation(
        control_net, val_stream=control_stream, device=device, spec=spec,
        batch_count=int(protocol.evaluation_batch_count),
    )
    del control_net
    cache_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "control_losses": [float(x) for x in control_losses],
        "control_mean": float(control_mean),
        "control_training": control_training,
        "cache_key": key,
        "base_ckpt_sha256": str(base_sha),
    }
    tmp = cache_path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, sort_keys=True, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(cache_path)
    return control_losses, control_mean, control_training


def _run_pair(
    row: dict[str, Any],
    *,
    protocol: FrozenCausalProtocol,
    protocol_hash: str,
    base_ckpt: Path,
    spec: BaseRunSpec,
    device: str,
    output_dir: Path,
) -> dict[str, Any]:
    candidate_id = str(row["candidate_id"])
    base_sha = _sha256(base_ckpt)
    if base_sha != protocol.base_checkpoint_sha256:
        raise ValueError("base checkpoint does not match frozen protocol")

    # Safety failures are retained as censor records and never imputed with an
    # invented utility label.
    if bool(row.get("hard_broken")) or bool(row.get("quarantined")):
        return {
            "record_type": "post_integration_pair",
            "candidate_id": candidate_id,
            "scale_path_id": protocol.scale_path_id,
            "protocol_id": protocol.protocol_id,
            "protocol_hash": protocol_hash,
            "split": split_for_candidate(candidate_id),
            "source_row_sha256": _source_sha(row),
            "status": "safety_veto_censored",
            "censor_reason": "source_probe_safety_veto",
            "treatment": {"status": "not_run"},
            "control": {"status": "not_run"},
            "outcome": None,
        }

    candidate = _candidate_from_row(row)
    treatment_net, extra = load_base(base_ckpt, spec, device=device)
    val_corpus = MemmapCorpus(DATA_DIR / DEV_BIN_NAME, vocab_size=int(spec.vocab_size))
    val_corpus.set_seq_len(int(spec.seq_len))
    val_stream = FixedValStream.from_payload(val_corpus, extra["val_stream"])
    batch_size = (
        int(protocol.training_batch_size) if device == "cuda" else CPU_PROBE_BATCH
    )
    checkpoint_path = output_dir / "treatment_checkpoints" / f"{candidate_id}.pt"
    resume_checkpoint = None
    if checkpoint_path.is_file():
        payload = _load_envelope(checkpoint_path)
        metadata = payload.get("metadata") or {}
        if (str(metadata.get("candidate_id")) != candidate_id
                or str(metadata.get("protocol_id")) != protocol.protocol_id
                or str(metadata.get("protocol_hash")) != protocol_hash
                or str(metadata.get("base_ckpt_sha256")) != base_sha):
            raise ValueError(
                f"treatment checkpoint identity mismatch for candidate {candidate_id}"
            )
        resume_checkpoint = checkpoint_path
    treatment_tel = probe(
        candidate,
        treatment_net,
        n_steps=int(protocol.post_integration_window_steps),
        spec=spec,
        device=device,
        batch_size=batch_size,
        crn_seed=0,
        checkpoint_path=checkpoint_path,
        resume_checkpoint_path=resume_checkpoint,
        checkpoint_metadata={
            "protocol_id": protocol.protocol_id,
            "protocol_hash": protocol_hash,
            "base_ckpt": str(base_ckpt),
            "base_ckpt_sha256": base_sha,
            "post_integration_window_steps": int(protocol.post_integration_window_steps),
        },
    )
    try:
        treatment_losses, treatment_mean = _fixed_validation(
            treatment_net, val_stream=val_stream, device=device, spec=spec,
            batch_count=int(protocol.evaluation_batch_count),
        )
    except FloatingPointError:
        # A genuine non-finite treatment result is a scientific censor, not an
        # infrastructure failure. The raw treatment telemetry is retained for
        # diagnosis and no utility value is invented.
        return {
            "record_type": "post_integration_pair",
            "candidate_id": candidate_id,
            "scale_path_id": protocol.scale_path_id,
            "protocol_id": protocol.protocol_id,
            "protocol_hash": protocol_hash,
            "split": split_for_candidate(candidate_id),
            "source_row_sha256": _source_sha(row),
            "status": "treatment_failed_censored",
            "censor_reason": "non_finite_post_integration_validation",
            "treatment": {
                "status": "diverged_censored",
                "telemetry": treatment_tel,
            },
            "control": {"status": "not_run"},
            "outcome": None,
        }

    # The control continues the unchanged base for the same update/token window.
    # Both arms start from the exact checkpoint and consume the same RNG-defined
    # training batches; only the presence of the growth operation differs. Because
    # this arm is candidate-independent, it is computed ONCE and cached (keyed by
    # base ckpt + protocol + budget); every later pair reuses the same per-batch
    # control loss vector, so the paired bootstrap below keeps its CRN pairing.
    control_losses, control_mean, control_training = _control_outcome(
        base_ckpt=base_ckpt,
        base_sha=base_sha,
        protocol_hash=protocol_hash,
        spec=spec,
        device=device,
        batch_size=batch_size,
        protocol=protocol,
        val_corpus=val_corpus,
        val_payload=extra["val_stream"],
        cache_dir=output_dir / "control_cache",
    )
    del treatment_net
    if treatment_tel.get("checkpoint_sha256") is None:
        raise RuntimeError("treatment checkpoint was not written")

    deltas = [control - treatment for control, treatment in zip(control_losses, treatment_losses)]
    stats = paired_bootstrap_ci(deltas, seed=0)
    permutation_p = paired_permutation_test(deltas, seed=0)
    pair = build_pair_manifest(
        candidate_id=candidate_id,
        scale_path_id=protocol.scale_path_id,
        base_checkpoint_sha256=base_sha,
        architecture_fingerprint=str(row.get("architecture_hash") or _digest(row.get("arch"))),
        candidate_birth_seed=int(row.get("generator_seed") or 0),
        data_stream_id=protocol.evaluation_stream_id,
        evaluator_id=f"{protocol.evaluation_stream_id}-b{protocol.evaluation_batch_count}",
        compute_budget_id=(
            f"treatment{protocol.post_integration_window_steps}-"
            f"control{protocol.control_training_steps}-"
            f"eval{protocol.evaluation_batch_count}-device{device}-mb{batch_size}"
        ),
        integration_location_id="last_block",
        identity_map_id="lego_identity_v1",
        optimizer_config_hash=_digest({
            "optimizer": spec.optimizer,
            "lr": float(spec.lr),
            "weight_decay": float(spec.weight_decay),
            "treatment_parameters": "island_only_fresh_state",
            "control_parameters": "full_base_resumed_state",
        }),
        scheduler_config_hash=_digest({"scheduler": "none"}),
        protocol_id=protocol.protocol_id,
        schema_version=int(protocol.schema_version),
    )
    valid, reason = validate_pair_manifest(pair)
    if not valid:
        raise ValueError(f"internal pair manifest invalid: {reason}")
    return {
        "record_type": "post_integration_pair",
        "candidate_id": candidate_id,
        "scale_path_id": protocol.scale_path_id,
        "protocol_id": protocol.protocol_id,
        "protocol_hash": protocol_hash,
        "split": split_for_candidate(candidate_id),
        "source_row_sha256": _source_sha(row),
        "status": "completed",
        "pair_manifest": pair,
        "treatment": {
            "role": "treatment",
            "status": "completed",
            "steps": int(protocol.post_integration_window_steps),
            "validation_losses": treatment_losses,
            "validation_mean_loss": treatment_mean,
            "telemetry": treatment_tel,
        },
        "control": {
            "role": "control",
            "mode": protocol.control_mode,
            "status": "completed",
            "steps": int(protocol.control_training_steps),
            "training": control_training,
            "validation_losses": control_losses,
            "validation_mean_loss": control_mean,
        },
        "outcome": {
            "utility_quality_delta": float(stats.mean_delta),
            "direction": "growth_better" if stats.mean_delta > 0 else "growth_not_better",
            "per_batch_deltas": [float(value) for value in deltas],
            "ci_low": float(stats.ci_low),
            "ci_high": float(stats.ci_high),
            "p_value": float(stats.p_value),
            "permutation_p_value": float(permutation_p),
            "n_batches": int(stats.n_samples),
        },
    }


def run(
    *,
    input_dataset: Path | list[Path],
    output_dataset: Path,
    protocol_path: Path,
    base_checkpoint: Path,
    scale: float,
    device: str,
    execute: bool,
    max_new_records: int | None = None,
) -> int:
    protocol, frozen = _load_protocol(protocol_path)
    profile = resolve_scale(scale)
    if profile.scale_path_id != protocol.scale_path_id:
        raise ValueError("CLI scale does not match frozen protocol scale_path_id")
    base_sha = _sha256(base_checkpoint)
    if base_sha != protocol.base_checkpoint_sha256:
        raise ValueError("base checkpoint SHA does not match frozen protocol")
    _, spec = scaled_spec(scale)
    input_paths = [input_dataset] if isinstance(input_dataset, Path) else list(input_dataset)
    if not input_paths:
        raise ValueError("at least one input dataset is required")
    rows = [row for path in input_paths for row in _read_rows(path)]
    by_candidate = _select_source_rows(
        rows, min_horizon=int(protocol.source_min_horizon)
    )
    if device == "cuda" and int(protocol.training_batch_size) != int(
        probe_micro_batch_for(scale)
    ):
        raise ValueError(
            "protocol training batch does not match the validated probe batch"
        )
    output_dataset.parent.mkdir(parents=True, exist_ok=True)
    done = _existing_ids(
        output_dataset,
        protocol_hash=str(frozen["protocol_hash"]),
        scale_path_id=protocol.scale_path_id,
    )
    if not execute:
        print(json.dumps({"planned": len(by_candidate), "already_done": len(done)}, sort_keys=True))
        return 0
    if max_new_records is not None and int(max_new_records) <= 0:
        raise ValueError("max_new_records must be positive when supplied")
    written = 0
    for cid in sorted(by_candidate):
        if cid in done:
            continue
        record = _run_pair(
            by_candidate[cid], protocol=protocol,
            protocol_hash=str(frozen["protocol_hash"]),
            base_ckpt=base_checkpoint, spec=spec, device=device,
            output_dir=output_dataset.parent,
        )
        _atomic_append(output_dataset, record)
        print(json.dumps({"candidate_id": cid, "status": record["status"]}, sort_keys=True))
        written += 1
        if max_new_records is not None and written >= int(max_new_records):
            break
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dataset", type=Path, action="append", required=True,
        help="probe dataset; repeat for the separate N3000 continuation dataset",
    )
    parser.add_argument("--output-dataset", type=Path, required=True)
    parser.add_argument("--protocol", dest="protocol_path", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-records", type=int, default=None)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    return run(**vars(args))


if __name__ == "__main__":
    raise SystemExit(main())
