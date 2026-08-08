#!/usr/bin/env python3
"""Run one pre-registered scale-1 large-micro-batch learning-rate arm."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, replace  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
SCALE_CODE = (
    ROOT / "experiments/growth_surrogate/2026-07-06-probe-discrimination/code"
)
for entry in (str(ROOT), str(SCALE_CODE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from evolutionai.data.corpus import MemmapCorpus, ShuffledSinglePassCorpus  # noqa: E402
from evolutionai.data.manifest import ManifestError, verify_manifest  # noqa: E402
from evolutionai.orchestration.wiring import build_base_network, build_train_loop  # noqa: E402
from evolutionai.runtime.precision import amp_dtype_for_name  # noqa: E402
from evolutionai.training.fixed_val_stream import FixedValStream  # noqa: E402
from evolutionai.training.grad_guard import NaNGuard  # noqa: E402
from evolutionai.training.losses import CrossEntropyLoss  # noqa: E402
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory  # noqa: E402
from train_scaled_base import scaled_spec  # noqa: E402

EXP_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = EXP_DIR / "results"
DATA_DIR = ROOT / "data"
MICRO_BATCH = 1536
ACCUM_STEPS = 1
STEPS = 200
EVAL_STEPS = frozenset({0, 50, 100, 150, 200})


def _emit(path: Path, event: dict[str, Any]) -> None:
    line = json.dumps(event, sort_keys=True)
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _release(*objects: object) -> None:
    del objects
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_arm(
    spec: Any, eta: float, micro_batch: int
) -> tuple[Any, Any, Any, Any, Any, Any]:
    torch.manual_seed(int(spec.torch_seed))
    net = build_base_network(spec).to("cuda")
    train_corpus = ShuffledSinglePassCorpus(
        DATA_DIR / "data.bin", vocab_size=int(spec.vocab_size), seed=int(spec.torch_seed)
    )
    train_corpus.set_seq_len(int(spec.seq_len))
    train_corpus.set_batch_size(int(micro_batch))
    dev_corpus = MemmapCorpus(DATA_DIR / "dev.bin", vocab_size=int(spec.vocab_size))
    dev_corpus.set_seq_len(int(spec.seq_len))
    dev_corpus.set_batch_size(int(micro_batch))
    optimizer = SFNorMuonFactory(warmup=int(spec.warmup_steps)).build(
        net,
        lr=float(eta),
        new_params=None,
        weight_decay=float(spec.weight_decay),
    )
    train_net = torch.compile(net) if bool(spec.compile_model) else net
    loss_fn = CrossEntropyLoss()
    loop = build_train_loop(
        net=train_net,
        corpus=train_corpus,
        optimizer=optimizer,
        schedule=None,
        loss_fn=loss_fn,
        grad_guard=NaNGuard(),
        device="cuda",
        val_corpus=dev_corpus,
        eval_every=0,
        perf_fast=bool(spec.perf_fast),
        amp_dtype="bf16",
        accum_steps=ACCUM_STEPS,
        checkpoint_blocks=not bool(spec.compile_model),
        profile_sample_every=50,
    )
    val_stream = FixedValStream.create(
        dev_corpus,
        n_batches=int(spec.val_batches),
        batch_size=int(spec.val_batch_size),
        seed=int(spec.val_stream_seed),
    )
    return net, train_corpus, dev_corpus, optimizer, loop, (loss_fn, val_stream)


def run_arm(
    eta: float,
    out_path: Path,
    overwrite: bool,
    *,
    micro_batch: int = MICRO_BATCH,
    steps: int = STEPS,
    warmup_steps: int | None = None,
    eval_every: int = 50,
) -> int:
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing arm result: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        out_path.unlink(missing_ok=True)

    profile, resolved = scaled_spec(1)
    spec = replace(
        resolved,
        micro_batch=int(micro_batch),
        accum_steps=ACCUM_STEPS,
        lr=float(eta),
        warmup_steps=(int(warmup_steps) if warmup_steps is not None else int(resolved.warmup_steps)),
    )
    started = time.perf_counter()
    net = train_corpus = dev_corpus = optimizer = loop = loss_fn = val_stream = None
    val_curve: list[tuple[int, float]] = []
    try:
        net, train_corpus, dev_corpus, optimizer, loop, val_parts = _build_arm(
            spec, eta, int(micro_batch)
        )
        loss_fn, val_stream = val_parts
        if int(net.num_params) != int(spec.expected_param_count):
            raise RuntimeError(
                f"architecture drift: built {net.num_params}, expected {spec.expected_param_count}"
            )
        first_rng = np.random.default_rng(0)
        first_x, _ = train_corpus.random_batch(int(micro_batch), first_rng)
        first_digest = hashlib.sha256(first_x.tobytes()).hexdigest()[:16]
        torch.cuda.reset_peak_memory_stats("cuda")
        _emit(
            out_path,
            {
                "event": "arm_start",
                "eta": float(eta),
                "profile_scale": float(profile.scale),
                "param_count": int(net.num_params),
                "micro_batch": int(micro_batch),
                "accum_steps": ACCUM_STEPS,
                "seq_len": int(spec.seq_len),
                "tokens_per_step": int(micro_batch) * ACCUM_STEPS * int(spec.seq_len),
                "steps": int(steps),
                "first_batch_digest": first_digest,
                "spec": asdict(spec),
            },
        )

        def evaluate(step: int) -> float:
            value = float(
                val_stream.evaluate(
                    net,
                    loss_fn=loss_fn,
                    device="cuda",
                    autocast_dtype=amp_dtype_for_name("bf16"),
                    perf_fast=bool(spec.perf_fast),
                )
            )
            val_curve.append((int(step), value))
            _emit(
                out_path,
                {
                    "event": "val",
                    "step": int(step),
                    "val_loss": value,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                    "vram_reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 3),
                    "vram_peak_reserved_gb": round(
                        torch.cuda.max_memory_reserved() / 2**30, 3
                    ),
                },
            )
            return value

        evaluate(0)

        completed = 0
        closing_loss = float("nan")
        for stop in range(int(eval_every), int(steps) + 1, int(eval_every)):
            segment = loop.run_segment(steps=stop - completed)
            used = int(getattr(segment, "steps_used", 0))
            completed += used
            closing_loss = float(getattr(segment, "closing_loss", float("nan")))
            if used != int(eval_every):
                break
            evaluate(completed)

        final_val = val_curve[-1][1] if val_curve else float("nan")
        valid = completed == int(steps) and math.isfinite(final_val)
        _emit(
            out_path,
            {
                "event": "arm_done",
                "eta": float(eta),
                "steps_used": completed,
                "closing_train_loss": closing_loss,
                "initial_val": val_curve[0][1] if val_curve else None,
                "final_val": final_val,
                "val_improved": bool(
                    len(val_curve) >= 2 and final_val < val_curve[0][1]
                ),
                "valid": bool(valid),
                "elapsed_s": round(time.perf_counter() - started, 3),
                "vram_peak_reserved_gb": round(
                    torch.cuda.max_memory_reserved() / 2**30, 3
                ),
            },
        )
        return 0 if valid else 1
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        is_oom = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
        _emit(
            out_path,
            {
                "event": "arm_invalid",
                "eta": float(eta),
                "reason": "cuda_oom" if is_oom else "runtime_error",
                "error": repr(exc),
                "elapsed_s": round(time.perf_counter() - started, 3),
            },
        )
        return 1
    finally:
        for corpus in (train_corpus, dev_corpus):
            close = getattr(corpus, "close", None)
            if callable(close):
                close()
        del loop, optimizer, net, train_corpus, dev_corpus, loss_fn, val_stream
        _release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eta", type=float, required=True, choices=(0.005, 0.01))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        print("CUDA is required for this experiment.", file=sys.stderr)
        return 3
    try:
        verify_manifest(DATA_DIR)
    except ManifestError as exc:
        print(f"dataset manifest invalid: {exc}", file=sys.stderr)
        return 3
    eta_label = str(args.eta).replace(".", "p")
    return run_arm(float(args.eta), RESULTS_DIR / f"eta_{eta_label}.jsonl", args.overwrite)


if __name__ == "__main__":
    raise SystemExit(main())
