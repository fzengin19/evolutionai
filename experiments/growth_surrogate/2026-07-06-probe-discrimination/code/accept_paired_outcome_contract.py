"""CPU acceptance for the treatment/control identity contract."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_outcome_contract import (  # noqa: E402
    build_pair_manifest,
    shared_identity,
    validate_pair_manifest,
)


def main() -> int:
    manifest = build_pair_manifest(
        candidate_id="candidate-17",
        scale_path_id="scale_1",
        base_checkpoint_sha256="a" * 64,
        architecture_fingerprint="arch-192-L7-H3-r0",
        candidate_birth_seed=17,
        data_stream_id="stream-0",
        evaluator_id="checkpoint_fixed_val_stream-v1",
        compute_budget_id="post-window-v1",
        integration_location_id="block-6",
        identity_map_id="identity-v1",
        optimizer_config_hash="b" * 64,
        scheduler_config_hash="c" * 64,
        protocol_id="causal-growth-v1",
        schema_version=7,
    )
    assert validate_pair_manifest(manifest) == (True, "ok")
    assert shared_identity(manifest)["data_stream_id"] == "stream-0"

    # Changing one shared condition must invalidate the pair. This catches a
    # control that accidentally uses a different checkpoint or compute window.
    changed = dict(manifest)
    changed["shared"] = dict(manifest["shared"], base_checkpoint_sha256="d" * 64)
    assert validate_pair_manifest(changed)[0] is False

    # Treatment and control are both required and must point to the same pair.
    missing_control = dict(manifest)
    missing_control.pop("control")
    assert validate_pair_manifest(missing_control)[1] == "missing_control_record"

    print("accept_paired_outcome_contract: GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
