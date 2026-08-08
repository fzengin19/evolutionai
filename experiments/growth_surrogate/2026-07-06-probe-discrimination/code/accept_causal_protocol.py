"""CPU acceptance for the explicit causal launch protocol."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from causal_protocol import (  # noqa: E402
    FrozenCausalProtocol,
    freeze_protocol,
    validate_frozen_manifest,
    validate_protocol,
)


def _protocol() -> FrozenCausalProtocol:
    return FrozenCausalProtocol(
        protocol_id="causal-growth-test",
        scale_path_id="scale_1",
        base_checkpoint_sha256="a" * 64,
        post_integration_window_steps=1000,
        control_training_steps=1000,
        training_batch_size=128,
        source_min_horizon=400,
        control_mode="continued_base",
        evaluation_stream_id="checkpoint_fixed_val_stream",
        evaluation_batch_count=40,
        n3000_fraction=0.5,
        n3000_strata=(
            ("finite_tail", 0.25),
            ("top_finite", 0.25),
            ("bottom_finite", 0.25),
            ("random_finite", 0.25),
        ),
        control_max_attempts=1,
        control_failure_status="control_failed_censored",
        storage_max_bytes=512 * 1024**3,
        checkpoint_max_bytes=2 * 1024**3,
        backpressure_policy="pause_at_atomic_record",
        primary_admission_metric="utility_quality_delta",
        admission_min_ci_lower_bound=0.0,
        review_interval_completed_candidates=100,
        environment_hash="b" * 64,
        split_manifest_hash="c" * 64,
        train_fraction=0.7,
        calibration_fraction=0.15,
        holdout_fraction=0.15,
        schema_version=7,
    )


def main() -> int:
    protocol = _protocol()
    assert validate_protocol(protocol) == (True, "ok")
    frozen = freeze_protocol(protocol)
    assert validate_frozen_manifest(frozen) == (True, "ok")

    changed = dict(frozen)
    changed["protocol_hash"] = "d" * 64
    assert validate_frozen_manifest(changed)[1] == "protocol_hash_mismatch"

    bad = _protocol().__class__(**{
        **_protocol().__dict__,
        "n3000_fraction": 0.0,
    })
    assert validate_protocol(bad)[1] == "invalid_n3000_fraction"

    unmatched = _protocol().__class__(**{
        **_protocol().__dict__,
        "control_training_steps": 0,
    })
    assert validate_protocol(unmatched)[1] == "unmatched_control_training_window"

    print("accept_causal_protocol: GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
