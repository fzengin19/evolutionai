"""Create the explicit, hash-bound Scale-1 causal campaign manifest.

This command is intentionally separate from the GPU runner.  It resolves the
actual base checkpoint and source hashes, writes one immutable protocol file,
and refuses to overwrite an existing file whose contents differ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
for path in (str(HERE), str(REPO)):
    if path not in sys.path:
        sys.path.insert(0, path)

from base_loader import resolve_base_ckpt  # noqa: E402
from causal_protocol import FrozenCausalProtocol, freeze_protocol  # noqa: E402
from causal_splits import FRACTIONS, split_manifest_hash  # noqa: E402


PROTOCOL_ID = "scale_1_growth_vs_continued_base_20260718"
CODE_INPUTS = (
    "autonomous_data_loop.py",
    "campaign_schema.py",
    "causal_protocol.py",
    "causal_splits.py",
    "continuation_runner.py",
    "inject.py",
    "metrics.py",
    "paired_outcome_contract.py",
    "post_integration_runner.py",
    "promotion_policy.py",
    "probe.py",
    "random_legos.py",
    "resumable_probe_checkpoint.py",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_paths(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: str(item)):
        digest.update(str(path.relative_to(REPO)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_protocol(*, base_checkpoint: Path, scale_path_id: str) -> dict:
    code_paths = [HERE / name for name in CODE_INPUTS]
    missing = [str(path) for path in code_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("protocol inputs missing: " + ", ".join(missing))
    base_sha = _sha256_file(base_checkpoint)
    protocol = FrozenCausalProtocol(
        protocol_id=PROTOCOL_ID,
        scale_path_id=str(scale_path_id),
        base_checkpoint_sha256=base_sha,
        post_integration_window_steps=1000,
        control_training_steps=1000,
        training_batch_size=128,
        source_min_horizon=400,
        control_mode="continued_base",
        evaluation_stream_id="checkpoint_fixed_val_stream",
        evaluation_batch_count=40,
        n3000_fraction=0.50,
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
        environment_hash=_sha256_paths(code_paths),
        split_manifest_hash=split_manifest_hash(),
        train_fraction=float(FRACTIONS["train"]),
        calibration_fraction=float(FRACTIONS["calibration"]),
        holdout_fraction=float(FRACTIONS["holdout"]),
        schema_version=7,
    )
    frozen = freeze_protocol(protocol)
    try:
        frozen["base_checkpoint_path"] = str(base_checkpoint.resolve().relative_to(REPO))
    except ValueError:
        frozen["base_checkpoint_path"] = str(base_checkpoint.resolve())
    frozen["split_manifest"] = {
        "contract": "causal_splits.py",
        "hash": protocol.split_manifest_hash,
    }
    frozen["environment_inputs"] = [str(path.relative_to(REPO)) for path in code_paths]
    return frozen


def write_frozen(path: Path, payload: dict) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise FileExistsError(
                f"refusing to overwrite a different frozen protocol: {path}"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--scale-path-id", default="scale_1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    write_frozen(
        args.output,
        build_protocol(
            base_checkpoint=args.base_checkpoint,
            scale_path_id=args.scale_path_id,
        ),
    )
    print(json.dumps({"output": str(args.output), "status": "frozen"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
