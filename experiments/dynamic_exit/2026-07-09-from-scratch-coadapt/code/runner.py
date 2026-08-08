"""Web-launched durable runner for the from-scratch co-adaptive exit arm."""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import evolutionai.orchestration.wiring as wiring
import evolutionai.training.losses as losses
import evolutionai.training.periodic_checkpoint as periodic_checkpoint
import scripts.train_base as base_runner
from coadaptive_network import build_coadaptive_network
from evolutionai.config.base_run import BASE_RUN_SPEC
from reference_driver import (
    REFERENCE_CHECKPOINT_STEPS,
    ReferenceStepCheckpointDriver,
    bind_runtime,
)
from scheduled_loss import ScheduledPonderCrossEntropy

TARGET_STEPS = 20_000
MICRO_BATCH = 64
ACCUM_STEPS = 2
TOKENS_PER_STEP = MICRO_BATCH * ACCUM_STEPS * int(BASE_RUN_SPEC.seq_len)
TARGET_TOKENS = TARGET_STEPS * TOKENS_PER_STEP
ADDED_GATE_PARAMS = 2 * (int(BASE_RUN_SPEC.dim) + 1)
EXPECTED_PARAMS = int(BASE_RUN_SPEC.expected_param_count) + ADDED_GATE_PARAMS
HISTORICAL_CONTROL = "base/main-backup-57m-5b-train"
HISTORICAL_CHECKPOINT_SHA256 = "eeb58ff2308d1691ca36ef8f852764581b9926b3d891afd75b707f88dea6f4f6"
HISTORICAL_TELEMETRY = REPO / "runs" / HISTORICAL_CONTROL / "telemetry.jsonl"

_MODULE = None
_TELEMETRY = None
_ORIGINAL_BUILD_BASE = wiring.build_base_network
_ORIGINAL_CROSS_ENTROPY = losses.CrossEntropyLoss
_ORIGINAL_DRIVER = periodic_checkpoint.PeriodicCheckpointDriver
_ORIGINAL_TELEMETRY = base_runner._RunTelemetry


class ExperimentTelemetry(base_runner._RunTelemetry):
    """Add gate-policy telemetry without changing the production runner."""

    def __init__(self, path: Path) -> None:
        global _TELEMETRY
        super().__init__(path)
        self._historical_val = self._load_historical_val()
        _TELEMETRY = self
        bind_runtime(_MODULE, self)

    @staticmethod
    def _load_historical_val() -> dict[int, float]:
        values: dict[int, float] = {}
        with HISTORICAL_TELEMETRY.open(encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                if event.get("event") == "val":
                    values[int(event["step"])] = float(event["val_loss"])
        if not values:
            raise RuntimeError(
                f"historical control has no validation events: {HISTORICAL_TELEMETRY}"
            )
        return values

    def emit(self, event: dict) -> None:
        enriched = dict(event)
        if enriched.get("event") == "start":
            enriched.update(
                {
                    "experiment": "from_scratch_coadaptive_exit",
                    "historical_control": HISTORICAL_CONTROL,
                    "historical_checkpoint_sha256": (HISTORICAL_CHECKPOINT_SHA256),
                    "reference_checkpoint_steps": list(REFERENCE_CHECKPOINT_STEPS),
                }
            )
        if enriched.get("event") == "val":
            historical = self._historical_val.get(int(enriched["step"]))
            if historical is not None:
                enriched["historical_val_loss"] = historical
                enriched["historical_minus_coadaptive"] = historical - float(enriched["val_loss"])
        super().emit(enriched)
        if enriched.get("event") == "val" and _MODULE is not None:
            snapshot = _MODULE.telemetry_snapshot()
            super().emit(
                {
                    "event": "dynamic_exit",
                    "step": int(enriched["step"]),
                    "historical_val_loss": enriched.get("historical_val_loss"),
                    "historical_minus_coadaptive": enriched.get("historical_minus_coadaptive"),
                    **snapshot,
                }
            )


def _build_experiment_network(spec):
    global _MODULE
    base = _ORIGINAL_BUILD_BASE(spec)
    _MODULE = build_coadaptive_network(base)
    bind_runtime(_MODULE, _TELEMETRY)
    return _MODULE


def experiment_spec():
    return replace(
        BASE_RUN_SPEC,
        expected_param_count=EXPECTED_PARAMS,
        target_tokens=TARGET_TOKENS,
        min_tokens_before_freeze=TARGET_TOKENS + TOKENS_PER_STEP,
        eval_every_steps=1_000,
        micro_batch=MICRO_BATCH,
        accum_steps=ACCUM_STEPS,
        ckpt_keep=0,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(REPO)
    torch._dynamo.config.recompile_limit = max(int(torch._dynamo.config.recompile_limit), 64)

    wiring.build_base_network = _build_experiment_network
    periodic_checkpoint.PeriodicCheckpointDriver = ReferenceStepCheckpointDriver
    base_runner._RunTelemetry = ExperimentTelemetry

    class BoundScheduledLoss(ScheduledPonderCrossEntropy):
        def __init__(self, **kwargs) -> None:
            if _MODULE is None:
                raise RuntimeError("experiment network must be built before its loss")
            super().__init__(_MODULE, **kwargs)

    losses.CrossEntropyLoss = BoundScheduledLoss
    try:
        code = base_runner.main(
            ["--run-dir", str(args.run_dir)],
            spec=experiment_spec(),
        )
    finally:
        wiring.build_base_network = _ORIGINAL_BUILD_BASE
        periodic_checkpoint.PeriodicCheckpointDriver = _ORIGINAL_DRIVER
        losses.CrossEntropyLoss = _ORIGINAL_CROSS_ENTROPY
        base_runner._RunTelemetry = _ORIGINAL_TELEMETRY
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
