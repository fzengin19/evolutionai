"""Delivery 3: the optimizer calibration, then the nine training cells.

Order is the contract's and is not negotiable at run time: two calibration
runs, the learning rate chosen from them by a frozen rule, then three sizes by
three seeds on the frozen corpus. Nothing here scores a query and nothing here
reads the test stream.

Resumable by result file: a cell whose `.json` already exists is skipped, so an
interrupted grid continues rather than retraining what it already has. A cell
that ran short, or whose loss curve carried a substituted zero, is written down
as such -- `run_segment` swallows its own exceptions and returns a short curve,
so the step count is checked rather than assumed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

PACKAGE_NAME = "binding_microscope"

if __package__ in (None, ""):  # script form; see generate.py for why
    import importlib
    import importlib.util

    _CODE_DIR = pathlib.Path(__file__).resolve().parent
    _spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME, _CODE_DIR / "__init__.py",
        submodule_search_locations=[str(_CODE_DIR)],
    )
    assert _spec is not None and _spec.loader is not None
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[PACKAGE_NAME] = _module
    _spec.loader.exec_module(_module)
    instrument = importlib.import_module(f"{PACKAGE_NAME}.instrument")
    stream_mod = importlib.import_module(f"{PACKAGE_NAME}.stream")
else:
    from . import instrument
    from . import stream as stream_mod

import numpy as np
import torch

from evolutionai.core.types.records import PrecisionContext, PrecisionKind
from evolutionai.training.losses import CrossEntropyLoss

PREREGISTRATION_ID = "binding_recombination_prereg_d"
AMENDMENT_ID = "binding_recombination_prereg_d_amendment"
COMPUTE_AMENDMENT_ID = "binding_recombination_compute_path_amendment"
# Declared in `preregistration_compute_path_amendment.md` and identical in
# every arm. TF32 is a process-global torch flag, so it is set HERE and
# never at import: `measure.py` runs in its own process and stays fp32.
BF16 = PrecisionContext(kind=PrecisionKind.BF16, scaler_enabled=False, scaler=None)
EVAL_EVERY = 2_000
PROGRESS_EVERY = 1_000
SCORING_BATCH = 256


def _lane() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def exact_loss(net, stream, device: str) -> tuple[float, int]:
    """Token-weighted held-out loss over the WHOLE stream, in one division.

    `preregistration_d.md` section 2: a mean of per-batch means is the defect
    the padding invariant exists to name, so the sums are accumulated and
    divided once.
    """
    loss_fn = CrossEntropyLoss(reduction="sum", ignore_index=stream_mod.IGNORE)
    total = 0.0
    tokens = 0
    was_training = bool(net.training)
    net.eval()
    try:
        with torch.no_grad():
            for x_np, y_np in stream.ordered_batches(SCORING_BATCH):
                x = torch.as_tensor(np.asarray(x_np), device=device, dtype=torch.long)
                y = torch.as_tensor(np.asarray(y_np), device=device, dtype=torch.long)
                logits = net(x)
                out = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                total += float(out.scalar)
                tokens += int(out.token_count)
    finally:
        if was_training:
            net.train()
    return total / tokens, tokens


def train_one(
    name: str,
    *,
    size: str,
    seed: int,
    learning_rate: float,
    corpus,
    device: str,
    results_dir: pathlib.Path,
    vocab_size: int,
    holdout=None,
) -> dict:
    result_path = results_dir / f"{name}.json"
    if result_path.exists():
        print(f"[skip] {name} already has a result", flush=True)
        return json.loads(result_path.read_text())

    net = instrument.build_net(size, seed, device, vocab_size)
    store = instrument.checkpoint_store()
    loop = instrument.build_loop(
        net=net,
        corpus=corpus,
        learning_rate=learning_rate,
        device=device,
        precision_ctx=BF16,
        val_corpus=holdout,
        eval_every=EVAL_EVERY if holdout is not None else 0,
        evaluator_seed=0 if holdout is not None else None,
        checkpoint_store=store,
    )
    # `TrainLoopImpl` seeds its batch sampler with a hardcoded 0, so without
    # this every seed would see the identical batch ORDER and the grid would
    # vary initialisation only. Recorded in the result either way.
    loop.set_rng_state(np.random.default_rng(seed).bit_generator.state)

    record = instrument.loop_record(loop, net)
    print(f"[start] {name} params={record['parameters']} lr={learning_rate}", flush=True)

    def on_progress(snapshot) -> None:
        if snapshot.step % PROGRESS_EVERY == 0:
            print(
                f"[{name}] step {snapshot.step} loss {snapshot.loss:.4f} lr {snapshot.lr:.2e}",
                flush=True,
            )

    started = time.time()
    segment = loop.run_segment(steps=instrument.TOTAL_STEPS, on_progress=on_progress)
    elapsed = time.time() - started

    curve = list(segment.loss_curve)
    result = {
        "name": name,
        "size": size,
        "seed": seed,
        "learning_rate": learning_rate,
        "steps_requested": instrument.TOTAL_STEPS,
        "steps_used": int(segment.steps_used),
        "ran_to_budget": int(segment.steps_used) == instrument.TOTAL_STEPS,
        "substituted_zero_losses": sum(1 for value in curve if value == 0.0),
        "closing_loss": float(segment.closing_loss),
        "loss_curve_every_100": [float(v) for v in curve[::100]],
        "first_loss": float(curve[0]) if curve else None,
        "wall_seconds": elapsed,
        "batch_order_seeded_by_cell_seed": True,
        "corpus": corpus.path,
        "vocab_size": vocab_size,
        "objects": record,
    }
    if holdout is not None:
        loss, tokens = exact_loss(net, holdout, device)
        result["holdout_exact_loss"] = loss
        result["holdout_tokens"] = tokens
        result["holdout_sampled_loss_evaldriver"] = float(
            loop.evaluator.evaluate(net, holdout, steps=8)
        )

    checkpoint = results_dir / "checkpoints" / f"{name}.pt"
    store.save(checkpoint, net, loop.optimizer, None, int(segment.steps_used), {"name": name})
    result["checkpoint"] = str(checkpoint)
    result_path.write_text(json.dumps(result, indent=1, ensure_ascii=True, sort_keys=True))
    print(f"[done] {name} in {elapsed:.0f}s closing_loss={segment.closing_loss:.4f}", flush=True)
    del net, loop
    torch.cuda.empty_cache()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate, then train the grid.")
    parser.add_argument(
        "--root", type=pathlib.Path, default=None,
        help="directory holding `corpus/` and `training/`; the default is this "
             "lane's `results/`, which is the arm collected first",
    )
    args = parser.parse_args(argv)
    lane = _lane()
    root = args.root if args.root is not None else lane / "results"
    corpus_dir = root / "corpus"
    results_dir = root / "training"
    (results_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    corpus_manifest = json.loads((corpus_dir / "manifest.json").read_text())
    vocab_size = int(corpus_manifest["vocab_size"])
    arm = corpus_manifest.get("arm", "arm_observed")
    print(f"[arm] {arm} vocab {vocab_size}", flush=True)

    if not torch.cuda.is_available():
        print("no CUDA device; this lane trains on the GPU only", file=sys.stderr)
        return 2
    device = "cuda"

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    width = instrument.STREAM_WIDTH
    batch = instrument.BATCH_SIZE
    print("[load] calibration streams", flush=True)
    calibration = stream_mod.SceneStream(
        corpus_dir / "calibration_training.jsonl", width, batch)
    holdout = stream_mod.SceneStream(
        corpus_dir / "calibration_holdout.jsonl", width, batch)

    calibration_results = []
    for learning_rate in instrument.LEARNING_RATES:
        name = f"calibration_lr_{learning_rate:g}"
        calibration_results.append(train_one(
            name,
            size=instrument.CALIBRATION_SIZE,
            seed=instrument.CALIBRATION_SEED,
            learning_rate=learning_rate,
            corpus=calibration,
            device=device,
            results_dir=results_dir,
            vocab_size=vocab_size,
            holdout=holdout,
        ))

    # Frozen rule: lowest exact held-out loss; an exact tie takes the smaller
    # learning rate. Nothing else may enter this choice.
    chosen = min(
        calibration_results,
        key=lambda r: (r["holdout_exact_loss"], r["learning_rate"]),
    )
    learning_rate = chosen["learning_rate"]
    manifest = {
        "preregistration_id": PREREGISTRATION_ID,
        "amendment_id": AMENDMENT_ID,
        "arm": arm,
        "vocab_size": vocab_size,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "batch_size": batch,
        "compute_amendment_id": COMPUTE_AMENDMENT_ID,
        "max_seq_len": instrument.MAX_SEQ_LEN,
        "stream_width": width,
        "tf32": True,
        "autocast": "bf16",
        "total_steps": instrument.TOTAL_STEPS,
        "warmup_steps": instrument.WARMUP_STEPS,
        "plateau_end": instrument.PLATEAU_END,
        "calibration": {
            r["name"]: {
                "learning_rate": r["learning_rate"],
                "holdout_exact_loss": r["holdout_exact_loss"],
                "holdout_sampled_loss_evaldriver": r["holdout_sampled_loss_evaldriver"],
                "steps_used": r["steps_used"],
            }
            for r in calibration_results
        },
        "learning_rate_chosen": learning_rate,
        "learning_rate_chosen_by": "lowest exact loss on the 4000 held-out "
                                   "calibration scenes; exact tie -> smaller rate",
        "sizes": {
            name: {
                "dim": shape.dim, "n_heads": shape.n_heads,
                "head_dim": shape.head_dim, "n_layers": shape.n_layers,
            }
            for name, shape in instrument.SIZES.items()
        },
        "seeds": list(instrument.SEEDS),
        "cells": {},
    }
    (results_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=True, sort_keys=True))
    print(f"[lr] chosen {learning_rate}", flush=True)

    del calibration, holdout
    print("[load] training stream", flush=True)
    training = stream_mod.SceneStream(corpus_dir / "training.jsonl", width, batch)

    for size in instrument.SIZES:
        for seed in instrument.SEEDS:
            name = f"{size}_seed{seed}"
            result = train_one(
                name,
                size=size,
                seed=seed,
                learning_rate=learning_rate,
                corpus=training,
                device=device,
                results_dir=results_dir,
                vocab_size=vocab_size,
                holdout=None,
            )
            manifest["cells"][name] = {
                "parameters": result["objects"]["parameters"],
                "steps_used": result["steps_used"],
                "ran_to_budget": result["ran_to_budget"],
                "substituted_zero_losses": result["substituted_zero_losses"],
                "closing_loss": result["closing_loss"],
                "wall_seconds": result["wall_seconds"],
                "checkpoint": result["checkpoint"],
            }
            (results_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=1, ensure_ascii=True, sort_keys=True))

    print("[grid] complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
