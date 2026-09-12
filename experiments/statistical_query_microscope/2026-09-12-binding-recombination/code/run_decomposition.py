"""Read the checkpoints that exist and take the 2x2. No training, no corpus.

`preregistration_decomposition.md` is the contract. Six checkpoints a run --
the trajectory delivery's five plus the grid's own end of training -- three
probe sets, four contrasts, each in four forms, each with a paired bootstrap
interval.

The probe sets are the trajectory delivery's, rebuilt by the same deterministic
rule and then CHECKED against the line indices that delivery recorded, so this
analysis cannot quietly score a different set of scenes than the trajectory it
is read beside.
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
    decompose_mod = importlib.import_module(f"{PACKAGE_NAME}.decompose")
    instrument = importlib.import_module(f"{PACKAGE_NAME}.instrument")
    trajectory = importlib.import_module(f"{PACKAGE_NAME}.trajectory")
else:
    from . import decompose as decompose_mod
    from . import instrument, trajectory

import torch


def _lane() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def probe_sets(root: pathlib.Path, width: int):
    """The trajectory delivery's sets, rebuilt and then checked against its
    manifest. A mismatch stops the analysis: scoring a different population
    than the trajectory it is read beside is the one error that would look
    like a result."""
    sets = trajectory.build_sets(root / "corpus", width)
    manifest_path = root / "trajectory" / "probe_manifest.json"
    recorded = {entry["name"]: entry["line_indices"]
                for entry in json.loads(manifest_path.read_text())["sets"]}
    for probe_set in sets:
        if probe_set.line_indices != recorded.get(probe_set.name):
            raise AssertionError(
                f"{probe_set.name}: the rebuilt probe set does not match "
                f"{manifest_path}")
    return sets


def checkpoint_path(root: pathlib.Path, name: str, step: int) -> pathlib.Path:
    if step == decompose_mod.GRID_STEP:
        return root / "training" / "checkpoints" / f"{name}.pt"
    return root / "trajectory" / "checkpoints" / f"{name}_step{step}.pt"


def run_arm(root: pathlib.Path, device: str) -> dict:
    corpus_manifest = json.loads((root / "corpus" / "manifest.json").read_text())
    vocab_size = int(corpus_manifest["vocab_size"])
    arm = corpus_manifest.get("arm", "arm_observed")
    sets = probe_sets(root, instrument.STREAM_WIDTH)
    print(f"[arm] {arm} vocab {vocab_size} "
          f"sets {' '.join(f'{s.name}={len(s)}' for s in sets)}", flush=True)

    store = instrument.checkpoint_store()
    out = {
        "preregistration_id": decompose_mod.PREREGISTRATION_ID,
        "arm": arm,
        "vocab_size": vocab_size,
        "bootstrap": decompose_mod.BOOTSTRAP,
        "interval": list(decompose_mod.INTERVAL),
        "bootstrap_seed": decompose_mod.BOOTSTRAP_SEED,
        "sd_floor": decompose_mod.SD_FLOOR,
        "steps": list(decompose_mod.CHECKPOINT_STEPS),
        "primary_set": "dev_novel",
        "test_block": "not opened",
        "cells": {},
    }
    for size in instrument.SIZES:
        for seed in instrument.SEEDS:
            name = f"{size}_seed{seed}"
            # One `Indices` per cell: every checkpoint and every probe set of
            # this cell draws from the same seeded generator, so the bands are
            # comparable across steps. Section 5.
            indices = decompose_mod.Indices()
            cell_out = {"steps": {}}
            for step in decompose_mod.CHECKPOINT_STEPS:
                path = checkpoint_path(root, name, step)
                if not path.exists():
                    cell_out["steps"][str(step)] = {"status": "n/a; no checkpoint"}
                    continue
                net = instrument.build_net(size, seed, device, vocab_size)
                store.load(path, net)
                started = time.time()
                per_set = {}
                for probe_set in sets:
                    logits = decompose_mod.answer_logits(net, probe_set, device)
                    row = decompose_mod.decompose(logits, probe_set.records, indices)
                    row["stability"] = decompose_mod.stability(row["pooled"])
                    per_set[probe_set.name] = row
                cell_out["steps"][str(step)] = {
                    "status": "measured", "sets": per_set,
                    "seconds": time.time() - started,
                }
                del net
                torch.cuda.empty_cache()
                inter = per_set["dev_novel"]["stability"]["interaction"]
                print(f"[{name}] step {step:5d} interaction={inter['reported']:>12} "
                      f"mean={per_set['dev_novel']['pooled']['interaction|N=mean|raw']['mean']:+.3f}",
                      flush=True)

            def verdict_at(step, contrast, cell_out=cell_out):
                entry = cell_out["steps"].get(str(step), {})
                if entry.get("status") != "measured":
                    return "n/a"
                return entry["sets"]["dev_novel"]["stability"][contrast]["reported"]

            cell_out["first_clearing_dev_novel"] = decompose_mod.first_clearing(
                list(decompose_mod.CHECKPOINT_STEPS), verdict_at)
            out["cells"][name] = cell_out
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Checkpoint-only candidate-logit decomposition. No training.")
    parser.add_argument("--root", type=pathlib.Path, required=True,
                        help="the arm directory holding `corpus/`, `training/`, `trajectory/`")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        print("no CUDA device; this lane scores on the GPU only", file=sys.stderr)
        return 2
    device = "cuda"
    # Section 3 reads raw logits and `measure.py` scores in fp32; TF32 is left
    # off here for the same reason it is off there.
    torch.backends.cuda.matmul.allow_tf32 = False

    out_dir = args.root / "decomposition"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = run_arm(args.root, device)
    path = out_dir / "decomposition.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=True, sort_keys=True))
    print(f"[decomposition] {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
