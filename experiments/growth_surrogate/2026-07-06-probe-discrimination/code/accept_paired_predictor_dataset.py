#!/usr/bin/env python3
"""CPU acceptance checks for paired-outcome predictor materialization."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import paired_outcome_contract as C
import paired_predictor_dataset as P
import train_paired_xgboost as X
from causal_protocol import FrozenCausalProtocol, freeze_protocol
from causal_splits import FRACTIONS, split_for_candidate, split_manifest_hash
from paired_outcome_contract import build_pair_manifest


def _protocol_manifest() -> dict:
    return freeze_protocol(
        FrozenCausalProtocol(
            protocol_id="protocol-a",
            scale_path_id="scale_1",
            base_checkpoint_sha256="b" * 64,
            post_integration_window_steps=400,
            control_training_steps=400,
            training_batch_size=8,
            source_min_horizon=400,
            control_mode="continued_base",
            evaluation_stream_id="stream",
            evaluation_batch_count=8,
            n3000_fraction=0.5,
            n3000_strata=(
                ("finite_tail", 0.25),
                ("top_finite", 0.25),
                ("bottom_finite", 0.25),
                ("random_finite", 0.25),
            ),
            control_max_attempts=2,
            control_failure_status="control_failed",
            storage_max_bytes=10_000_000,
            checkpoint_max_bytes=5_000_000,
            backpressure_policy="pause_at_atomic_record",
            primary_admission_metric="utility_quality_delta",
            admission_min_ci_lower_bound=0.0,
            review_interval_completed_candidates=10,
            environment_hash="e" * 64,
            split_manifest_hash=split_manifest_hash(),
            train_fraction=FRACTIONS["train"],
            calibration_fraction=FRACTIONS["calibration"],
            holdout_fraction=FRACTIONS["holdout"],
            schema_version=7,
        )
    )


PROTOCOL = _protocol_manifest()


def _observation(
    candidate_id: str,
    n: int,
    *,
    split: str | None = None,
    stamp_split: bool = True,
) -> dict:
    resolved_split = split if split is not None else split_for_candidate(candidate_id)
    selection_context = {
        "confirmatory_cohort_member": False,
        "excluded_from_fit": False,
    }
    if stamp_split:
        selection_context["permanent_split"] = resolved_split
    return {
        "candidate_id": candidate_id,
        "N": n,
        "dataset_schema_version": 7,
        "architecture_hash": f"arch-{candidate_id}",
        "base_ckpt_sha256": "b" * 64,
        "scale_path_id": "scale_1",
        "generator_seed": 7,
        "candidate_genome": {
            "depth": 2,
            "lego_param_frac": 0.1,
        },
        "base_context": {"scale_path_id": "scale_1"},
        "selection_context": selection_context,
        "features": {
            "loss_drop_vs_base_last": float(n) / 1000.0,
            "late_slope": -0.01,
        },
        "cost": {"step_time": 0.2},
        "broken": {"diverge": False},
    }


def _row_sha(row: dict) -> str:
    raw = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _outcome(
    candidate_id: str,
    value: float,
    split: str | None = None,
    *,
    source_row: dict | None = None,
    pair_seed: int = 7,
    evaluator_id: str = "eval",
    top_scale_path_id: str = "scale_1",
) -> dict:
    treatment_losses = [1.0 + index / 100.0 for index in range(8)]
    control_losses = [loss + value for loss in treatment_losses]
    pair = build_pair_manifest(
        candidate_id=candidate_id,
        scale_path_id="scale_1",
        base_checkpoint_sha256="b" * 64,
        architecture_fingerprint=f"arch-{candidate_id}",
        candidate_birth_seed=pair_seed,
        data_stream_id="stream",
        evaluator_id=evaluator_id,
        compute_budget_id="budget",
        integration_location_id="append",
        identity_map_id="identity",
        optimizer_config_hash="0" * 64,
        scheduler_config_hash="1" * 64,
        protocol_id="protocol-a",
        schema_version=7,
    )
    return {
        "record_type": "post_integration_pair",
        "candidate_id": candidate_id,
        "scale_path_id": top_scale_path_id,
        "protocol_id": "protocol-a",
        "protocol_hash": PROTOCOL["protocol_hash"],
        "pair_manifest": pair,
        "source_row_sha256": _row_sha(source_row) if source_row is not None else None,
        "status": "completed",
        "split": split if split is not None else split_for_candidate(candidate_id),
        "treatment": {
            "role": "treatment",
            "status": "completed",
            "steps": 400,
            "validation_losses": treatment_losses,
            "validation_mean_loss": sum(treatment_losses) / len(treatment_losses),
            "telemetry": {
                "checkpoint_sha256": "c" * 64,
                "run_config": {"batch_size": 8},
            },
        },
        "control": {
            "role": "control",
            "status": "completed",
            "mode": "continued_base",
            "steps": 400,
            "validation_losses": control_losses,
            "validation_mean_loss": sum(control_losses) / len(control_losses),
            "training": {"batch_size": 8, "steps": 400},
        },
        "outcome": {
            "utility_quality_delta": value,
            "per_batch_deltas": [value] * 8,
            "n_batches": 8,
        },
    }


def test_join_and_stage_boundary() -> None:
    observations = [
        _observation("a", 50),
        _observation("a", 125),
        _observation("a", 400),
        _observation("b", 50),
        _observation("b", 125),
        _observation("b", 400),
    ]
    outcomes = [
        _outcome("a", 0.2, source_row=observations[2]),
        _outcome("b", -0.1, source_row=observations[5]),
    ]
    rows = P.build_examples(observations, outcomes, feature_horizon=50, frozen_manifest=PROTOCOL)
    assert len(rows) == 2
    assert any(math.isclose(rows[0].target, value, abs_tol=1e-12) for value in (-0.1, 0.2))
    for row in rows:
        assert not any(name.startswith("n125__") for name in row.features)
        assert "candidate_id" not in row.features


def test_split_mismatch_rejected() -> None:
    observations = [
        _observation("a", 50, split="holdout"),
        _observation("a", 400, split="holdout"),
    ]
    outcomes = [_outcome("a", 0.2, "train", source_row=observations[-1])]
    try:
        P.build_examples(observations, outcomes, feature_horizon=50, frozen_manifest=PROTOCOL)
    except ValueError as exc:
        assert "split mismatch" in str(exc)
    else:
        raise AssertionError("split mismatch was accepted")


def test_protocol_mixture_rejected() -> None:
    observations = [
        _observation("a", 50),
        _observation("a", 400),
        _observation("b", 50),
        _observation("b", 400),
    ]
    outcomes = [
        _outcome("a", 0.2, "train", source_row=observations[1]),
        _outcome("b", 0.1, "train", source_row=observations[3]),
    ]
    outcomes[1]["protocol_id"] = "protocol-b"
    try:
        P.build_examples(observations, outcomes, feature_horizon=50, frozen_manifest=PROTOCOL)
    except ValueError as exc:
        assert "identity" in str(exc) or "protocol" in str(exc)
    else:
        raise AssertionError("mixed protocols were accepted")


def test_source_hash_and_duplicate_horizon_rejected() -> None:
    first = _observation("a", 50)
    deepest = _observation("a", 400)
    outcome = _outcome("a", 0.2, source_row=deepest)
    tampered = dict(deepest)
    tampered["features"] = dict(deepest["features"], late_slope=-99.0)
    for observations, expected in (
        ([first, tampered], "source row hash"),
        ([first, deepest, deepest], "duplicate"),
    ):
        try:
            P.build_examples(observations, [outcome], feature_horizon=50, frozen_manifest=PROTOCOL)
        except ValueError as exc:
            assert expected in str(exc)
        else:
            raise AssertionError(f"{expected} violation was accepted")


def test_confirmatory_is_never_fit_eligible() -> None:
    rows = [_observation("a", 50), _observation("a", 400)]
    rows[-1]["selection_context"]["excluded_from_fit"] = True
    rows[-1]["selection_context"]["confirmatory_cohort_member"] = True
    example = P.build_examples(
        rows,
        [_outcome("a", 0.2, source_row=rows[-1])],
        feature_horizon=50,
        frozen_manifest=PROTOCOL,
    )[0]
    assert example.fit_eligible is False
    assert example.cohort == "confirmatory"


def test_missing_cohort_flags_fail_closed() -> None:
    rows = [_observation("a", 50), _observation("a", 400)]
    for row in rows:
        row["selection_context"].pop("excluded_from_fit")
        row["selection_context"].pop("confirmatory_cohort_member")
    try:
        P.build_examples(
            rows,
            [_outcome("a", 0.2, source_row=rows[-1])],
            feature_horizon=50,
            frozen_manifest=PROTOCOL,
        )
    except ValueError as exc:
        assert "cohort flags" in str(exc)
    else:
        raise AssertionError("missing cohort flags became fit eligible")


def test_missing_candidate_seed_fails_closed() -> None:
    rows = [_observation("a", 50), _observation("a", 400)]
    for row in rows:
        row.pop("generator_seed")
    try:
        P.build_examples(
            rows,
            [_outcome("a", 0.2, source_row=rows[-1], pair_seed=0)],
            feature_horizon=50,
            frozen_manifest=PROTOCOL,
        )
    except ValueError as exc:
        assert "generator_seed" in str(exc)
    else:
        raise AssertionError("missing candidate seed aliased to zero")


def test_identity_fields_fail_closed() -> None:
    zero_seed_rows = [_observation("a", 50), _observation("a", 400)]
    for row in zero_seed_rows:
        row["generator_seed"] = 0
    zero_seed_example = P.build_examples(
        zero_seed_rows,
        [_outcome("a", 0.2, source_row=zero_seed_rows[-1], pair_seed=0)],
        feature_horizon=50,
        frozen_manifest=PROTOCOL,
    )[0]
    assert zero_seed_example.candidate_id == "a"

    missing_id_rows = [_observation("a", 50), _observation("a", 400)]
    missing_id_rows[0].pop("candidate_id")
    negative_seed_rows = [_observation("a", 50), _observation("a", 400)]
    for row in negative_seed_rows:
        row["generator_seed"] = -1
    cases = (
        (missing_id_rows, _outcome("a", 0.2, source_row=missing_id_rows[-1]), "candidate_id"),
        (
            negative_seed_rows,
            _outcome("a", 0.2, source_row=negative_seed_rows[-1]),
            "generator_seed",
        ),
    )
    for rows, outcome, expected in cases:
        try:
            P.build_examples(
                rows,
                [outcome],
                feature_horizon=50,
                frozen_manifest=PROTOCOL,
            )
        except ValueError as exc:
            assert expected in str(exc)
        else:
            raise AssertionError(f"invalid observation {expected} was accepted")


def test_cohort_flags_require_json_booleans() -> None:
    for value in (0, 1, "false", None):
        rows = [_observation("a", 50), _observation("a", 400)]
        rows[0]["selection_context"]["excluded_from_fit"] = value
        rows[0]["selection_context"]["confirmatory_cohort_member"] = value
        try:
            P.build_examples(
                rows,
                [_outcome("a", 0.2, source_row=rows[-1])],
                feature_horizon=50,
                frozen_manifest=PROTOCOL,
            )
        except ValueError as exc:
            assert "Boolean cohort flags" in str(exc)
        else:
            raise AssertionError(f"non-Boolean cohort flags were accepted: {value!r}")


def test_frozen_protocol_and_lineage_are_mandatory() -> None:
    rows = [_observation("a", 50), _observation("a", 400)]
    outcome = _outcome("a", 0.2, source_row=rows[-1])
    wrong_protocol = json.loads(json.dumps(PROTOCOL))
    wrong_protocol["protocol_hash"] = "0" * 64
    try:
        P.build_examples(rows, [outcome], feature_horizon=50, frozen_manifest=wrong_protocol)
    except ValueError as exc:
        assert "frozen protocol" in str(exc)
    else:
        raise AssertionError("invalid frozen protocol was accepted")

    tampered = _outcome("a", 0.2, source_row=rows[-1], pair_seed=99)
    try:
        P.build_examples(rows, [tampered], feature_horizon=50, frozen_manifest=PROTOCOL)
    except ValueError as exc:
        assert "candidate_birth_seed" in str(exc)
    else:
        raise AssertionError("pair lineage mismatch was accepted")

    wrong_split_contract = json.loads(json.dumps(PROTOCOL))
    wrong_split_contract["protocol"]["split_manifest_hash"] = "d" * 64
    from causal_protocol import FrozenCausalProtocol, freeze_protocol

    raw = wrong_split_contract["protocol"]
    raw["n3000_strata"] = tuple(tuple(item) for item in raw["n3000_strata"])
    wrong_split_contract = freeze_protocol(FrozenCausalProtocol(**raw))
    try:
        P.build_examples(rows, [outcome], feature_horizon=50, frozen_manifest=wrong_split_contract)
    except ValueError as exc:
        assert "split manifest" in str(exc)
    else:
        raise AssertionError("wrong frozen split contract was accepted")


def test_causal_target_is_recomputed_from_both_arms() -> None:
    rows = [_observation("a", 50), _observation("a", 400)]
    outcome = _outcome("a", 0.2, source_row=rows[-1])
    outcome["outcome"]["utility_quality_delta"] = 999.0
    try:
        P.build_examples(
            rows,
            [outcome],
            feature_horizon=50,
            frozen_manifest=PROTOCOL,
        )
    except ValueError as exc:
        assert "utility_quality_delta" in str(exc)
    else:
        raise AssertionError("unverified causal target was accepted")

    outcome = _outcome("a", 0.2, source_row=rows[-1])
    outcome["outcome"]["utility_quality_delta"] = 0.2000000005
    expected = P._validate_causal_outcome(outcome, PROTOCOL["protocol"])
    example = P.build_examples(
        rows,
        [outcome],
        feature_horizon=50,
        frozen_manifest=PROTOCOL,
    )[0]
    assert example.target == expected
    assert example.target != outcome["outcome"]["utility_quality_delta"]


def test_source_minimum_horizon_is_enforced() -> None:
    rows = [_observation("a", 50), _observation("a", 125)]
    try:
        P.build_examples(
            rows,
            [_outcome("a", 0.2, source_row=rows[-1])],
            feature_horizon=50,
            frozen_manifest=PROTOCOL,
        )
    except ValueError as exc:
        assert "source_min_horizon" in str(exc)
    else:
        raise AssertionError("outcome backed by a pre-N400 source was accepted")


def test_pair_conditions_and_top_level_scale_are_cohort_bound() -> None:
    rows = [
        _observation("a", 50),
        _observation("a", 400),
        _observation("b", 50),
        _observation("b", 400),
    ]
    outcomes = [
        _outcome("a", 0.2, source_row=rows[1]),
        _outcome("b", 0.1, source_row=rows[3], evaluator_id="different-evaluator"),
    ]
    try:
        P.build_examples(rows, outcomes, feature_horizon=50, frozen_manifest=PROTOCOL)
    except ValueError as exc:
        assert "evaluator_id" in str(exc)
    else:
        raise AssertionError("mixed evaluator conditions were pooled")

    wrong_scale = _outcome("a", 0.2, source_row=rows[1], top_scale_path_id="scale_10")
    try:
        P.build_examples(rows[:2], [wrong_scale], feature_horizon=50, frozen_manifest=PROTOCOL)
    except ValueError as exc:
        assert "top-level scale" in str(exc)
    else:
        raise AssertionError("top-level outcome scale mismatch was accepted")


def test_pair_identity_types_are_exact() -> None:
    rows = [_observation("candidate", 50), _observation("candidate", 400)]
    for row in rows:
        row["generator_seed"] = 1
    outcome = _outcome("candidate", 0.2, source_row=rows[-1], pair_seed=1)
    pair = outcome["pair_manifest"]
    pair["shared"]["candidate_birth_seed"] = True
    pair["protocol_hash"] = C._sha256(
        {"contract_version": C.PAIR_CONTRACT_VERSION, **pair["shared"]}
    )
    pair["pair_id"] = C._sha256(
        {"candidate_id": pair["candidate_id"], "protocol_hash": pair["protocol_hash"]}
    )
    pair["treatment"]["pair_id"] = pair["pair_id"]
    pair["control"]["pair_id"] = pair["pair_id"]
    try:
        P.build_examples(rows, [outcome], feature_horizon=50, frozen_manifest=PROTOCOL)
    except ValueError as exc:
        assert "pair" in str(exc) and "identity" in str(exc)
    else:
        raise AssertionError("Boolean pair birth seed was admitted as integer identity")


def test_causal_evidence_fields_are_independently_verified() -> None:
    rows = [_observation("a", 50), _observation("a", 400)]
    cases: list[tuple[dict, str]] = []
    wrong_mean = _outcome("a", 0.2, source_row=rows[-1])
    wrong_mean["treatment"]["validation_mean_loss"] += 0.1
    cases.append((wrong_mean, "validation mean"))
    wrong_delta = _outcome("a", 0.2, source_row=rows[-1])
    wrong_delta["outcome"]["per_batch_deltas"][0] += 0.1
    cases.append((wrong_delta, "per-batch delta"))
    wrong_control = _outcome("a", 0.2, source_row=rows[-1])
    wrong_control["control"]["validation_mean_loss"] += 0.1
    cases.append((wrong_control, "control validation mean"))
    wrong_last_delta = _outcome("a", 0.2, source_row=rows[-1])
    wrong_last_delta["outcome"]["per_batch_deltas"][-1] += 0.1
    cases.append((wrong_last_delta, "per-batch delta"))
    wrong_count = _outcome("a", 0.2, source_row=rows[-1])
    wrong_count["outcome"]["n_batches"] = int(wrong_count["outcome"]["n_batches"]) + 1
    cases.append((wrong_count, "batch count"))
    for outcome, expected in cases:
        try:
            P.build_examples(rows, [outcome], feature_horizon=50, frozen_manifest=PROTOCOL)
        except ValueError as exc:
            assert expected in str(exc)
        else:
            raise AssertionError(f"corrupt causal {expected} was accepted")


def test_retired_horizon_is_rejected() -> None:
    row = _observation("a", 20)
    try:
        P.build_examples(
            [row],
            [_outcome("a", 0.2, source_row=row)],
            feature_horizon=50,
            frozen_manifest=PROTOCOL,
        )
    except ValueError as exc:
        assert "unsupported observation horizon" in str(exc)
    else:
        raise AssertionError("retired N20 observation was accepted")


def test_missing_split_is_derived_only_when_consistent() -> None:
    rows = [
        _observation("a", 50, stamp_split=False),
        _observation("a", 400, stamp_split=False),
    ]
    example = P.build_examples(
        rows,
        [_outcome("a", 0.2, source_row=rows[-1])],
        feature_horizon=50,
        frozen_manifest=PROTOCOL,
    )[0]
    assert example.split_provenance == "derived"
    rows[0]["selection_context"]["permanent_split"] = split_for_candidate("a")
    try:
        P.build_examples(
            rows,
            [_outcome("a", 0.2, source_row=rows[-1])],
            feature_horizon=50,
            frozen_manifest=PROTOCOL,
        )
    except ValueError as exc:
        assert "partially stamped" in str(exc)
    else:
        raise AssertionError("partially stamped split provenance was accepted")


def test_materializer_seals_holdout_and_confirmatory() -> None:
    ids: dict[str, str] = {}
    index = 0
    while set(ids) != {"train", "calibration", "holdout"}:
        candidate_id = f"candidate-{index}"
        ids.setdefault(split_for_candidate(candidate_id), candidate_id)
        index += 1
    observations = [_observation(cid, horizon) for cid in ids.values() for horizon in (50, 400)]
    confirmatory_id = next(iter(ids.values()))
    for row in observations:
        if row["candidate_id"] == confirmatory_id:
            row["selection_context"]["excluded_from_fit"] = True
            row["selection_context"]["confirmatory_cohort_member"] = True
    deepest = {row["candidate_id"]: row for row in observations if row["N"] == 400}
    outcomes = [
        _outcome(candidate_id, 0.1, source_row=row) for candidate_id, row in deepest.items()
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        observation_path = root / "observations.jsonl"
        outcome_path = root / "outcomes.jsonl"
        protocol_path = root / "protocol.json"
        output_path = root / "paired.json"
        observation_path.write_text(
            "".join(json.dumps(row) + "\n" for row in observations), encoding="utf-8"
        )
        outcome_path.write_text(
            "".join(json.dumps(row) + "\n" for row in outcomes), encoding="utf-8"
        )
        protocol_path.write_text(json.dumps(PROTOCOL) + "\n", encoding="utf-8")
        payload = P.materialize(
            observation_paths=[observation_path],
            outcome_path=outcome_path,
            protocol_path=protocol_path,
            output_path=output_path,
            feature_horizon=50,
        )
        assert all(row["split"] != "holdout" for row in payload["examples"])
        assert all(row["fit_eligible"] for row in payload["examples"])
        assert Path(payload["sealed_files"]["holdout"]["path"]).is_file()
        assert Path(payload["sealed_files"]["confirmatory"]["path"]).is_file()
        for cohort in ("holdout", "confirmatory"):
            sealed = payload["sealed_files"][cohort]
            sealed_payload = json.loads(Path(sealed["path"]).read_text(encoding="utf-8"))
            assert sealed_payload["cohort"] == cohort
            assert len(sealed_payload["examples"]) == sealed["count"]
        confirmatory_payload = json.loads(
            Path(payload["sealed_files"]["confirmatory"]["path"]).read_text(encoding="utf-8")
        )
        assert confirmatory_payload["examples"], "confirmatory seal must not be empty"
        assert all(row["fit_eligible"] is False for row in confirmatory_payload["examples"])
        counts = X.validate_sealed_files(payload)
        assert counts["holdout"] == payload["sealed_files"]["holdout"]["count"]


def test_censor_accounting_ignores_unrelated_records() -> None:
    rows = [_observation("a", 50), _observation("a", 400)]
    completed = _outcome("a", 0.2, source_row=rows[-1])
    censored = {
        "record_type": "post_integration_pair",
        "candidate_id": "b",
        "protocol_id": "protocol-a",
        "protocol_hash": PROTOCOL["protocol_hash"],
        "status": "control_failed_censored",
    }
    unrelated = {"record_type": "heartbeat", "status": "completed"}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        observation_path = root / "observations.jsonl"
        outcome_path = root / "outcomes.jsonl"
        protocol_path = root / "protocol.json"
        output_path = root / "paired.json"
        observation_path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        outcome_path.write_text(
            "".join(json.dumps(value) + "\n" for value in (completed, censored, unrelated)),
            encoding="utf-8",
        )
        protocol_path.write_text(json.dumps(PROTOCOL) + "\n", encoding="utf-8")
        payload = P.materialize(
            observation_paths=[observation_path],
            outcome_path=outcome_path,
            protocol_path=protocol_path,
            output_path=output_path,
            feature_horizon=50,
        )
        assert payload["outcome_status_counts"] == {
            "completed": 1,
            "control_failed_censored": 1,
        }
        source = payload["outcome_source"]
        raw = outcome_path.read_bytes()
        assert source["byte_length"] == len(raw)
        assert source["sha256"] == hashlib.sha256(raw).hexdigest()


def test_writer_lock_is_exclusive() -> None:
    rows = [_observation("a", 50), _observation("a", 400)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        observation_path = root / "observations.jsonl"
        outcome_path = root / "outcomes.jsonl"
        protocol_path = root / "protocol.json"
        output_path = root / "paired.json"
        observation_path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        outcome_path.write_text(
            json.dumps(_outcome("a", 0.2, source_row=rows[-1])) + "\n",
            encoding="utf-8",
        )
        protocol_path.write_text(json.dumps(PROTOCOL) + "\n", encoding="utf-8")
        lock = P._acquire_materialize_lock(root / ".paired.json.lock")
        try:
            try:
                P.materialize(
                    observation_paths=[observation_path],
                    outcome_path=outcome_path,
                    protocol_path=protocol_path,
                    output_path=output_path,
                    feature_horizon=50,
                )
            except RuntimeError as exc:
                assert "writer already active" in str(exc)
            else:
                raise AssertionError("concurrent materializer was accepted")
        finally:
            lock.close()


def test_stale_lock_file_does_not_block_retry() -> None:
    rows = [_observation("a", 50), _observation("a", 400)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        observation_path = root / "observations.jsonl"
        outcome_path = root / "outcomes.jsonl"
        protocol_path = root / "protocol.json"
        output_path = root / "paired.json"
        observation_path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        outcome_path.write_text(
            json.dumps(_outcome("a", 0.2, source_row=rows[-1])) + "\n",
            encoding="utf-8",
        )
        protocol_path.write_text(json.dumps(PROTOCOL) + "\n", encoding="utf-8")
        (root / ".paired.json.lock").write_text("stale", encoding="utf-8")
        P.materialize(
            observation_paths=[observation_path],
            outcome_path=outcome_path,
            protocol_path=protocol_path,
            output_path=output_path,
            feature_horizon=50,
        )
        assert output_path.is_file()


def test_interrupted_materialization_cleans_and_retries() -> None:
    rows = [_observation("a", 50), _observation("a", 400)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        observation_path = root / "observations.jsonl"
        outcome_path = root / "outcomes.jsonl"
        protocol_path = root / "protocol.json"
        output_path = root / "paired.json"
        observation_path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        outcome_path.write_text(
            json.dumps(_outcome("a", 0.2, source_row=rows[-1])) + "\n",
            encoding="utf-8",
        )
        protocol_path.write_text(json.dumps(PROTOCOL) + "\n", encoding="utf-8")
        original = P._atomic_write_text
        calls = 0

        def fail_second(path: Path, text: str) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected write failure")
            original(path, text)

        P._atomic_write_text = fail_second
        try:
            try:
                P.materialize(
                    observation_paths=[observation_path],
                    outcome_path=outcome_path,
                    protocol_path=protocol_path,
                    output_path=output_path,
                    feature_horizon=50,
                )
            except RuntimeError as exc:
                assert "injected" in str(exc)
            else:
                raise AssertionError("injected write failure did not propagate")
        finally:
            P._atomic_write_text = original
        assert not output_path.exists()
        assert not output_path.with_name("paired.holdout.json").exists()
        assert not output_path.with_name("paired.confirmatory.json").exists()
        P.materialize(
            observation_paths=[observation_path],
            outcome_path=outcome_path,
            protocol_path=protocol_path,
            output_path=output_path,
            feature_horizon=50,
        )
        assert output_path.is_file()


def test_encoder_fits_training_categories_only() -> None:
    train = [{"features": {"kind": "seen", "value": 1.0}}]
    encoder = X.fit_encoder(train)
    assert "kind==seen" in encoder["feature_names"]
    assert "kind==hidden" not in encoder["feature_names"]
    matrix = X.transform([{"features": {"kind": "hidden", "value": 2.0}}], encoder)
    unknown_index = encoder["feature_names"].index("kind==__unknown__")
    assert matrix[0, unknown_index] == 1.0


def test_numeric_encoder_uses_train_median_and_missing_indicator() -> None:
    train = [
        {"features": {"value": 1.0}},
        {"features": {"value": 9.0}},
        {"features": {"value": None}},
    ]
    encoder = X.fit_encoder(train)
    assert encoder["numeric_medians"]["value"] == 5.0
    matrix = X.transform([{"features": {}}], encoder)
    value_index = encoder["feature_names"].index("value")
    missing_index = encoder["feature_names"].index("value__missing")
    assert matrix[0, value_index] == 5.0
    assert matrix[0, missing_index] == 1.0
    assert X._finite_target_number(True) is None


def test_spearman_uses_average_ranks_for_ties() -> None:
    value = X._spearman(
        np.asarray([0.0, 0.0, 1.0]),
        np.asarray([0.0, 1.0, 2.0]),
    )
    assert abs(value - 0.8660254037844387) < 1e-12


def test_predictor_admission_requires_unique_candidates() -> None:
    duplicate_train = [{"candidate_id": "a"}] * X.MIN_TRAIN_ROWS
    duplicate_calibration = [{"candidate_id": "b"}] * X.MIN_CALIBRATION_ROWS
    for rows, split in ((duplicate_train, "train"), (duplicate_calibration, "calibration")):
        try:
            X.require_unique_candidates(rows, split=split)
        except ValueError as exc:
            assert "duplicate candidate" in str(exc)
        else:
            raise AssertionError(f"duplicate {split} rows satisfied label admission")


def test_xgboost_best_iteration_is_used() -> None:
    class _Model:
        best_iteration = 2

        def predict(self, matrix: object, *, iteration_range: tuple[int, int]) -> np.ndarray:
            assert matrix == "matrix"
            assert iteration_range == (0, 3)
            return np.asarray([1.0])

        def __getitem__(self, item: slice) -> str:
            assert item == slice(None, 3)
            return "best-model"

    model = _Model()
    assert X.predict_best_iteration(model, "matrix").tolist() == [1.0]
    assert X.slice_best_iteration(model) == "best-model"


def test_model_artifact_publication_is_atomic_and_bound() -> None:
    class _Model:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail

        def save_model(self, path: Path) -> None:
            if self.fail:
                raise RuntimeError("injected model write failure")
            Path(path).write_bytes(b"model")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dataset = root / "dataset.json"
        dataset.write_text("{}\n", encoding="utf-8")
        output = root / "model-artifact"
        X.publish_model_artifact(
            output_dir=output,
            model=_Model(),
            encoder={"feature_names": ["x"]},
            report={"model": "test"},
            dataset_path=dataset,
            dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
            protocol_id="protocol-a",
            protocol_hash="a" * 64,
        )
        manifest = json.loads((output / "artifact.json").read_text(encoding="utf-8"))
        assert manifest["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
        assert set(manifest["files"]) == {"encoder.json", "model.ubj", "report.json"}

        failed = root / "failed-artifact"
        try:
            X.publish_model_artifact(
                output_dir=failed,
                model=_Model(fail=True),
                encoder={},
                report={},
                dataset_path=dataset,
                dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                protocol_id="protocol-a",
                protocol_hash="a" * 64,
            )
        except RuntimeError as exc:
            assert "injected" in str(exc)
        else:
            raise AssertionError("injected model publication failure did not propagate")
        assert not failed.exists()

        expected_dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()

        class _MutatingModel(_Model):
            def save_model(self, path: Path) -> None:
                super().save_model(path)
                dataset.write_text('{"changed":true}\n', encoding="utf-8")

        changed = root / "changed-artifact"
        try:
            X.publish_model_artifact(
                output_dir=changed,
                model=_MutatingModel(),
                encoder={},
                report={},
                dataset_path=dataset,
                dataset_sha256=expected_dataset_hash,
                protocol_id="protocol-a",
                protocol_hash="a" * 64,
            )
        except ValueError as exc:
            assert "dataset changed" in str(exc)
        else:
            raise AssertionError("model publication rebound to a changed dataset")
        assert not changed.exists()

        dataset.write_text("{}\n", encoding="utf-8")
        original_write = X.atomic_write_text
        writes = 0

        def fail_late(path: Path, text: str, **kwargs: object) -> None:
            nonlocal writes
            writes += 1
            if writes == 2:
                raise RuntimeError("injected late publication failure")
            original_write(path, text, **kwargs)

        X.atomic_write_text = fail_late
        late = root / "late-failure"
        try:
            try:
                X.publish_model_artifact(
                    output_dir=late,
                    model=_Model(),
                    encoder={},
                    report={},
                    dataset_path=dataset,
                    dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                    protocol_id="protocol-a",
                    protocol_hash="a" * 64,
                )
            except RuntimeError as exc:
                assert "late publication" in str(exc)
            else:
                raise AssertionError("late publication failure did not propagate")
        finally:
            X.atomic_write_text = original_write
        assert not late.exists()


def _write_trainer_artifact(
    root: Path,
    *,
    train_count: int,
    calibration_count: int,
    duplicate_train: bool = False,
) -> Path:
    protocol_path = root / "protocol.json"
    protocol_path.write_text(json.dumps(PROTOCOL) + "\n", encoding="utf-8")
    sealed_files: dict[str, dict[str, object]] = {}
    for cohort in ("holdout", "confirmatory"):
        path = root / f"{cohort}.json"
        path.write_text("{}\n", encoding="utf-8")
        sealed_files[cohort] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "count": 0,
        }
    examples = []
    for split, count in (("train", train_count), ("calibration", calibration_count)):
        for index in range(count):
            candidate_id = (
                "duplicate" if split == "train" and duplicate_train else f"{split}-{index}"
            )
            examples.append(
                {
                    "candidate_id": candidate_id,
                    "split": split,
                    "protocol_id": PROTOCOL["protocol"]["protocol_id"],
                    "protocol_hash": PROTOCOL["protocol_hash"],
                    "feature_horizon": 50,
                    "fit_eligible": True,
                    "features": {"value": float(index)},
                    "target": float(index) / max(count, 1),
                }
            )
    payload = {
        "artifact_schema": 3,
        "primary_target": "utility_quality_delta",
        "feature_horizon": 50,
        "frozen_protocol": {
            "path": str(protocol_path),
            "sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
            "protocol_id": PROTOCOL["protocol"]["protocol_id"],
            "protocol_hash": PROTOCOL["protocol_hash"],
        },
        "sealed_files": sealed_files,
        "examples": examples,
    }
    dataset = root / "trainer-dataset.json"
    dataset.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return dataset


def _run_trainer_main(
    dataset: Path, output_dir: Path, *, execute: bool = False, xgboost: object | None = None
) -> tuple[int, str]:
    original_argv = sys.argv
    previous_xgboost = sys.modules.get("xgboost")
    sys.argv = [
        "train_paired_xgboost.py",
        "--dataset",
        str(dataset),
        "--output-dir",
        str(output_dir),
    ]
    if execute:
        sys.argv.append("--execute")
    if xgboost is not None:
        sys.modules["xgboost"] = xgboost
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            code = X.main()
    finally:
        sys.argv = original_argv
        if previous_xgboost is None:
            sys.modules.pop("xgboost", None)
        else:
            sys.modules["xgboost"] = previous_xgboost
    return code, output.getvalue()


def test_trainer_preflight_enforces_unique_thresholds_and_seals() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        insufficient = _write_trainer_artifact(root, train_count=29, calibration_count=4)
        code, output = _run_trainer_main(insufficient, root / "insufficient-model")
        assert code == 0 and '"ready": false' in output

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        duplicated = _write_trainer_artifact(
            root, train_count=30, calibration_count=5, duplicate_train=True
        )
        code, output = _run_trainer_main(duplicated, root / "duplicate-model")
        assert code == 2 and "duplicate candidate" in output

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        corrupt = _write_trainer_artifact(root, train_count=30, calibration_count=5)
        payload = json.loads(corrupt.read_text(encoding="utf-8"))
        Path(payload["sealed_files"]["holdout"]["path"]).write_text("corrupt\n", encoding="utf-8")
        code, output = _run_trainer_main(corrupt, root / "corrupt-model")
        assert code == 2 and "hash mismatch" in output


def test_trainer_readiness_requires_both_thresholds() -> None:
    for train_count, calibration_count in ((30, 4), (29, 5)):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = _write_trainer_artifact(
                root, train_count=train_count, calibration_count=calibration_count
            )
            code, output = _run_trainer_main(artifact, root / "asymmetric-model")
            assert code == 0 and '"ready": false' in output, (
                f"train={train_count} calibration={calibration_count} must not be ready"
            )


def test_trainer_rejects_corrupt_confirmatory_seal() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        corrupt = _write_trainer_artifact(root, train_count=30, calibration_count=5)
        payload = json.loads(corrupt.read_text(encoding="utf-8"))
        Path(payload["sealed_files"]["confirmatory"]["path"]).write_text(
            "corrupt\n", encoding="utf-8"
        )
        code, output = _run_trainer_main(corrupt, root / "corrupt-confirmatory-model")
        assert code == 2 and "hash mismatch" in output


def test_trainer_publishes_only_early_stopping_winner() -> None:
    class _Matrix:
        def __init__(self, data: np.ndarray, *, label: np.ndarray, feature_names: list[str]):
            self.data = data
            self.label = label
            self.feature_names = feature_names

    class _Booster:
        best_iteration = 2

        def __init__(self, *, sliced: bool = False) -> None:
            self.sliced = sliced

        def predict(self, matrix: _Matrix, *, iteration_range: tuple[int, int]) -> np.ndarray:
            assert iteration_range == (0, 3)
            return np.zeros(len(matrix.label), dtype=np.float32)

        def __getitem__(self, item: slice) -> _Booster:
            assert item == slice(None, 3)
            return _Booster(sliced=True)

        def save_model(self, path: Path) -> None:
            Path(path).write_text("winner" if self.sliced else "all-rounds", encoding="utf-8")

    fake_xgboost = SimpleNamespace(
        DMatrix=_Matrix,
        train=lambda *args, **kwargs: _Booster(),
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dataset = _write_trainer_artifact(root, train_count=30, calibration_count=5)
        output_dir = root / "model"
        code, _ = _run_trainer_main(
            dataset,
            output_dir,
            execute=True,
            xgboost=fake_xgboost,
        )
        assert code == 0
        assert (output_dir / "model.ubj").read_text(encoding="utf-8") == "winner"
        report = json.loads((output_dir / "report.json").read_text(encoding="utf-8"))
        assert report["saved_boost_rounds"] == 3
        assert report["combined_metrics"]["spearman"] is None


def main() -> int:
    checks = [
        ("join and stage boundary", test_join_and_stage_boundary),
        ("split mismatch", test_split_mismatch_rejected),
        ("protocol mixture", test_protocol_mixture_rejected),
        ("source identity", test_source_hash_and_duplicate_horizon_rejected),
        ("confirmatory isolation", test_confirmatory_is_never_fit_eligible),
        ("missing cohort flags", test_missing_cohort_flags_fail_closed),
        ("missing seed", test_missing_candidate_seed_fails_closed),
        ("strict observation identity", test_identity_fields_fail_closed),
        ("Boolean cohort flags", test_cohort_flags_require_json_booleans),
        ("frozen protocol lineage", test_frozen_protocol_and_lineage_are_mandatory),
        ("causal target arithmetic", test_causal_target_is_recomputed_from_both_arms),
        ("source minimum horizon", test_source_minimum_horizon_is_enforced),
        ("shared pair conditions", test_pair_conditions_and_top_level_scale_are_cohort_bound),
        ("exact pair identity types", test_pair_identity_types_are_exact),
        ("causal evidence fields", test_causal_evidence_fields_are_independently_verified),
        ("retired horizon", test_retired_horizon_is_rejected),
        ("split provenance", test_missing_split_is_derived_only_when_consistent),
        ("sealed cohorts", test_materializer_seals_holdout_and_confirmatory),
        ("censor accounting", test_censor_accounting_ignores_unrelated_records),
        ("exclusive writer", test_writer_lock_is_exclusive),
        ("stale writer lock", test_stale_lock_file_does_not_block_retry),
        ("interrupted materializer", test_interrupted_materialization_cleans_and_retries),
        ("train-only encoder", test_encoder_fits_training_categories_only),
        ("numeric encoder", test_numeric_encoder_uses_train_median_and_missing_indicator),
        ("tie-correct spearman", test_spearman_uses_average_ranks_for_ties),
        ("unique predictor labels", test_predictor_admission_requires_unique_candidates),
        ("best XGBoost iteration", test_xgboost_best_iteration_is_used),
        ("atomic model artifact", test_model_artifact_publication_is_atomic_and_bound),
        (
            "trainer preflight boundaries",
            test_trainer_preflight_enforces_unique_thresholds_and_seals,
        ),
        (
            "trainer asymmetric readiness thresholds",
            test_trainer_readiness_requires_both_thresholds,
        ),
        (
            "trainer confirmatory seal integrity",
            test_trainer_rejects_corrupt_confirmatory_seal,
        ),
        ("trainer winner publication", test_trainer_publishes_only_early_stopping_winner),
    ]
    for label, check in checks:
        check()
        print(f"PASS {label}")
    print(f"GREEN {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
