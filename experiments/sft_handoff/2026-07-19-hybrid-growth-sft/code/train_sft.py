#!/usr/bin/env python3
"""Guarded SFT launcher for a geometry-frozen hybrid growth checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sft_pipeline import (
    SFT_CHECKPOINT_SCHEMA,
    SFTArrayCorpus,
    acquire_run_contract,
    canonical_payload_sha256,
    checkpoint_extra_or_raise,
    inspect_checkpoint_path,
    load_model_for_sft,
    peek_atomic_checkpoint,
    select_resume_checkpoint,
    tokenizer_assets_fingerprint,
    validate_corpus_snapshot,
    validate_growth_handoff,
    validate_resume_extra,
    validate_segment_completion,
    validate_sft_artifact,
)


@dataclass(frozen=True)
class SFTSpec:
    total_steps: int = 2_000
    warmup_steps: int = 100
    lr: float = 2e-5
    weight_decay: float = 0.1
    target_tokens_per_step: int = 8_192
    target_vram_gb: float = 13.0
    micro_batch_high: int = 128
    validation_batch_size: int = 1
    max_grad_norm: float = 1.0
    seed: int = 42
    min_growth_commits: int = 2
    max_growth_commits: int = 3


SPEC = SFTSpec()


class _Telemetry:
    def __init__(self, path: Path) -> None:
        self.path = path

    def emit(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, allow_nan=False, sort_keys=True)
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--trust-run-state-pickle",
        action="store_true",
        help="Allow deserializing a trusted local growth run_state.pkl during execution.",
    )
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def _manifest_payload(
    *,
    checkpoint_info: dict[str, Any],
    data_dir: Path,
    data_manifest: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    return {
        "lane": "hybrid_growth_response_only_sft_20260719",
        "input_checkpoint": checkpoint_info,
        "data_dir": str(data_dir.resolve()),
        "data_manifest_sha256": data_manifest["_manifest_file_sha256"],
        "data_source_sha256": data_manifest["source_sha256"],
        "tokenizer_fingerprint": data_manifest["tokenizer_fingerprint"],
        "artifact_contract_sha256": data_manifest["artifact_contract_sha256"],
        "execution": {
            "device": str(device),
            "amp_dtype": "bf16" if device == "cuda" else "fp32",
        },
        "sft_spec": asdict(SPEC),
    }


class _CompleteValidationEvaluator:
    """Evaluate the immutable validation split in a fixed complete order."""

    def evaluate(self, net: torch.nn.Module, corpus: SFTArrayCorpus, *, steps: int = 1) -> float:
        del steps
        state = corpus.get_sampler_state()
        corpus.set_sampler_state({"base_seed": 1, "epoch": 0, "cursor": 0})
        was_training = net.training
        net.eval()
        total_loss = 0.0
        total_tokens = 0
        try:
            with torch.no_grad():
                remaining = len(corpus)
                while remaining > 0:
                    size = min(corpus.batch_size, remaining)
                    x_np, y_np = corpus.random_batch(size, np.random.default_rng(0))
                    device = next(net.parameters()).device
                    x = torch.as_tensor(x_np, dtype=torch.long, device=device)
                    y = torch.as_tensor(y_np, dtype=torch.long, device=device)
                    device_type = torch.device(device).type
                    with torch.autocast(
                        device_type=device_type,
                        dtype=torch.bfloat16,
                        enabled=device_type == "cuda",
                    ):
                        logits = net(x)
                    flat_y = y.reshape(-1)
                    count = int((flat_y != -100).sum().item())
                    if count:
                        loss = torch.nn.functional.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            flat_y,
                            ignore_index=-100,
                            reduction="sum",
                        )
                        loss_value = float(loss.item())
                        if not math.isfinite(loss_value):
                            raise ValueError("non-finite validation loss")
                        total_loss += loss_value
                        total_tokens += count
                    remaining -= size
        finally:
            corpus.set_sampler_state(state)
            net.train(was_training)
        if total_tokens == 0:
            raise ValueError("validation split has no supervised assistant tokens")
        result = total_loss / total_tokens
        if not math.isfinite(result):
            raise ValueError("non-finite validation loss")
        return result


def main() -> int:
    args = parse_args()
    data_manifest_path = args.data_dir / "manifest.json"
    if not data_manifest_path.is_file():
        print(f"missing SFT manifest: {data_manifest_path}")
        return 2
    try:
        tokenizer_assets = Path(__file__).resolve().parents[4] / "data" / "tokenizer_assets"
        expected_tokenizer = tokenizer_assets_fingerprint(tokenizer_assets)
        data_manifest = validate_sft_artifact(
            args.data_dir,
            tokenizer_fingerprint=expected_tokenizer,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        print(f"refusing: invalid SFT artifact: {exc}")
        return 2
    checkpoint_file_info = inspect_checkpoint_path(args.input_checkpoint)
    if args.input_checkpoint.suffix == ".pkl" and not args.execute:
        print(
            json.dumps(
                {
                    "event": "limited_preflight",
                    "execute": False,
                    "checkpoint": checkpoint_file_info,
                    "data_counts": data_manifest["counts"],
                    "artifact_contract_sha256": data_manifest["artifact_contract_sha256"],
                    "note": "pickle was not deserialized; execution requires explicit trust",
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.input_checkpoint.suffix == ".pkl" and args.execute and not args.trust_run_state_pickle:
        print("refusing: --trust-run-state-pickle is required for trusted local pickle")
        return 3
    net, checkpoint_info = load_model_for_sft(
        args.input_checkpoint,
        trust_pickle=bool(args.trust_run_state_pickle),
    )
    try:
        validate_growth_handoff(
            checkpoint_info,
            min_commits=SPEC.min_growth_commits,
            max_commits=SPEC.max_growth_commits,
        )
    except ValueError as exc:
        print(f"refusing: {exc}")
        return 3
    architecture = net.architecture_record()
    seq_len = int(data_manifest["seq_len"])
    if seq_len > int(architecture.max_seq_len):
        print(
            f"refusing: SFT seq_len {seq_len} exceeds model max_seq_len {architecture.max_seq_len}"
        )
        return 3
    if int(data_manifest["vocab_size"]) != int(architecture.vocab_size):
        print("refusing: tokenizer/model vocab mismatch")
        return 3

    run_manifest = _manifest_payload(
        checkpoint_info=checkpoint_info,
        data_dir=args.data_dir,
        data_manifest=data_manifest,
        device=args.device,
    )
    run_manifest_sha256 = canonical_payload_sha256(run_manifest)
    print(
        json.dumps(
            {
                "event": "preflight",
                "execute": bool(args.execute),
                "checkpoint": checkpoint_info,
                "data_counts": data_manifest["counts"],
                "seq_len": seq_len,
                "spec": asdict(SPEC),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not args.execute:
        return 0
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable")
        return 4

    try:
        _run_lock = acquire_run_contract(
            args.run_dir,
            data_dir=args.data_dir,
            input_checkpoint=args.input_checkpoint,
            expected_manifest=run_manifest,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"refusing: {exc}")
        return 5
    # The run-specific lock is held until this process exits main().
    telemetry = _Telemetry(args.run_dir / "telemetry.jsonl")
    torch.manual_seed(SPEC.seed)
    net = net.to(args.device)

    from evolutionai.orchestration.wiring import autofit_batch_plan, build_train_loop
    from evolutionai.training.optimizer.adamw import AdamWFactory

    checkpoint_dir = args.run_dir / "checkpoints"
    resume_path = select_resume_checkpoint(checkpoint_dir)
    restored_preview: dict[str, Any] = {}
    if resume_path is not None:
        restored_preview = peek_atomic_checkpoint(resume_path)
        preview_extra = restored_preview["extra"]
        try:
            plan = validate_resume_extra(
                preview_extra,
                source_checkpoint_sha256=checkpoint_info["checkpoint_sha256"],
                data_manifest_sha256=run_manifest["data_manifest_sha256"],
                run_manifest_sha256=run_manifest_sha256,
                seq_len=seq_len,
                checkpoint_step=int(restored_preview["step"]),
                train_example_count=int(data_manifest["counts"]["train"]),
                validation_example_count=int(data_manifest["counts"]["validation"]),
                device=args.device,
            )
        except ValueError as exc:
            print(f"refusing: {exc}")
            return 5
    else:
        plan = autofit_batch_plan(
            net,
            optimizer_factory=AdamWFactory(),
            seq_len=seq_len,
            perf_fast=True,
            device=args.device,
            target_vram_gb=SPEC.target_vram_gb,
            target_tokens=SPEC.target_tokens_per_step,
            micro_batch_high=SPEC.micro_batch_high,
        )
    factory = AdamWFactory()
    optimizer = factory.build(net, lr=SPEC.lr, new_params=None, weight_decay=SPEC.weight_decay)

    from evolutionai.training.schedule.wsd import Wsd

    schedule = Wsd(
        max_lr=SPEC.lr,
        warmup=SPEC.warmup_steps,
        plateau_end=SPEC.total_steps * 8 // 10,
        total_steps=SPEC.total_steps,
    )
    from evolutionai.training.grad_guard import NaNGuard
    from evolutionai.training.losses import CrossEntropyLoss

    train_corpus = SFTArrayCorpus(args.data_dir, split="train")
    validation_corpus = SFTArrayCorpus(args.data_dir, split="validation")
    try:
        validate_corpus_snapshot(train_corpus, expected_manifest=data_manifest)
        validate_corpus_snapshot(validation_corpus, expected_manifest=data_manifest)
    except ValueError as exc:
        print(f"refusing: {exc}")
        return 5
    train_corpus.set_batch_size(plan.micro_batch)
    validation_corpus.set_batch_size(SPEC.validation_batch_size)
    loop = build_train_loop(
        net=net,
        corpus=train_corpus,
        optimizer=optimizer,
        schedule=schedule,
        loss_fn=CrossEntropyLoss(ignore_index=-100),
        grad_guard=NaNGuard(),
        device=args.device,
        perf_fast=True,
        amp_dtype="bf16" if args.device == "cuda" else "fp32",
        max_norm=SPEC.max_grad_norm,
        accum_steps=plan.accum_steps,
        telemetry_sink=telemetry,
    )

    from evolutionai.training.checkpoint import AtomicCheckpointStore
    from evolutionai.training.periodic_checkpoint import PeriodicCheckpointDriver

    closing = checkpoint_dir / "ckpt.pt"
    start_step = 0
    restored_extra: dict[str, Any] = {}
    store = AtomicCheckpointStore()
    if resume_path is not None:
        preview_sha = restored_preview.get("_file_sha256")
        restored = store.load(resume_path, net=net, optim=optimizer, scaler=None)
        if preview_sha is not None:
            current_sha = hashlib.sha256(Path(resume_path).read_bytes()).hexdigest()
            if current_sha != preview_sha:
                print("refusing: SFT checkpoint changed between inspection and restore")
                return 5
        restored_extra = dict(restored.get("extra") or {})
        try:
            restored_plan = validate_resume_extra(
                restored_extra,
                source_checkpoint_sha256=checkpoint_info["checkpoint_sha256"],
                data_manifest_sha256=run_manifest["data_manifest_sha256"],
                run_manifest_sha256=run_manifest_sha256,
                seq_len=seq_len,
                checkpoint_step=int(restored.get("step", -1)),
                train_example_count=int(data_manifest["counts"]["train"]),
                validation_example_count=int(data_manifest["counts"]["validation"]),
                device=args.device,
            )
        except ValueError as exc:
            print(f"refusing: {exc}")
            return 5
        if asdict(restored_plan) != asdict(plan) or int(restored.get("step", -1)) != int(
            restored_preview["step"]
        ):
            print("refusing: SFT checkpoint changed between inspection and restore")
            return 5
        start_step = int(restored.get("step", 0))
        PeriodicCheckpointDriver.apply_rng(restored_extra, loop)
        train_corpus.set_sampler_state(restored_extra["train_sampler_state"])
        validation_corpus.set_sampler_state(restored_extra["validation_sampler_state"])
        telemetry.emit({"event": "resumed", "step": start_step, "path": str(resume_path)})

    validation_history = list(restored_extra.get("validation_history", []))
    progress_state: dict[str, str | None] = {"fault": None}

    def extra(step: int) -> dict[str, Any]:
        payload = {
            "sft_checkpoint_schema": SFT_CHECKPOINT_SCHEMA,
            "source_checkpoint_sha256": checkpoint_info["checkpoint_sha256"],
            "data_manifest_sha256": run_manifest["data_manifest_sha256"],
            "run_manifest_sha256": run_manifest_sha256,
            "batch_plan": asdict(plan),
            "validation_history": validation_history,
            "train_sampler_state": train_corpus.get_sampler_state(),
            "validation_sampler_state": validation_corpus.get_sampler_state(),
            "consumed_sequence_tokens": int(step) * int(plan.effective_tokens),
        }
        return checkpoint_extra_or_raise(payload, progress_fault=progress_state["fault"])

    driver = PeriodicCheckpointDriver(
        loop=loop,
        store=store,
        net=net,
        optimizer=optimizer,
        ckpt_dir=checkpoint_dir,
        extra_fn=extra,
    )
    remaining = max(SPEC.total_steps - start_step, 0)
    start = time.perf_counter()
    evaluator = _CompleteValidationEvaluator()
    initial_validation = evaluator.evaluate(net, validation_corpus)
    validation_history.append({"step": start_step, "loss": initial_validation})
    telemetry.emit({"event": "validation", "step": start_step, "loss": initial_validation})
    if remaining == 0:
        telemetry.emit({"event": "already_complete", "step": start_step})
        return 0

    def on_progress(snapshot: Any) -> None:
        loss = float(snapshot.loss)
        if not math.isfinite(loss) or loss <= 0.0:
            progress_state["fault"] = "training step was non-finite or discarded"
        telemetry.emit(
            {
                "event": "step",
                "step": int(snapshot.step),
                "loss": loss if math.isfinite(loss) else None,
                "lr": float(snapshot.lr),
            }
        )

    result = driver.run(
        total_steps=remaining,
        start_step=start_step,
        on_progress=on_progress,
        stop_flag=lambda: progress_state["fault"] is not None,
    )
    closing_step = start_step + int(result.steps_used)
    try:
        validate_segment_completion(
            result,
            expected_steps=remaining,
            progress_fault=progress_state["fault"],
        )
    except ValueError as exc:
        print(f"refusing to save incomplete SFT state: {exc}")
        return 6
    closing_validation = evaluator.evaluate(net, validation_corpus)
    validation_history.append({"step": closing_step, "loss": closing_validation})
    telemetry.emit(
        {
            "event": "validation",
            "step": closing_step,
            "loss": closing_validation,
        }
    )
    store.save(
        path=closing,
        net=net,
        optim=optimizer,
        scaler=None,
        step=closing_step,
        extra=driver.runtime_extra(closing_step),
    )
    telemetry.emit(
        {
            "event": "done",
            "step": closing_step,
            "closing_loss": float(result.closing_loss),
            "elapsed_sec": time.perf_counter() - start,
            "checkpoint": str(closing),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
