"""The trajectory delivery: the same training, stopped early, with probes on.

`preregistration_trajectory.md` is the contract. Nothing here recalibrates a
learning rate, opens a test block, scores a structural candidate, or changes a
corpus: the rate is read back from the arm's own `training/manifest.json`, and
the schedule is constructed exactly as `train_grid.py` constructs it.

The one thing this file must not get wrong is section 2. `Wsd` warms up to step
500 and then holds `max_lr` until `plateau_end`, so steps 0-2000 of a
20,000-step run and of this one carry an identical learning rate, and this run
is a PREFIX of the run already on disk. Building the schedule with
`total_steps=2000` would default `plateau_end` to 1600 and start the decay
early, which is a different trajectory. So the schedule keeps its 20,000 steps
and the LOOP is stopped instead, and `_assert_schedule_is_the_long_one` says so
in code rather than in a comment.

Resumable by result file, like `train_grid.py`: a cell whose trajectory JSON
exists is skipped.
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
    trajectory = importlib.import_module(f"{PACKAGE_NAME}.trajectory")
else:
    from . import instrument
    from . import stream as stream_mod
    from . import trajectory

import numpy as np
import torch

from evolutionai.core.types.records import PrecisionContext, PrecisionKind

PREREGISTRATION_ID = trajectory.PREREGISTRATION_ID
# Identical to `train_grid.py`, and it has to be: a prefix measured under a
# different precision policy is not a prefix.
BF16 = PrecisionContext(kind=PrecisionKind.BF16, scaler_enabled=False, scaler=None)
PROGRESS_EVERY = 500


def _lane() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def _assert_schedule_is_the_long_one(loop) -> None:
    """Section 2, checked on the object rather than trusted."""
    schedule = loop.schedule
    if (int(schedule.total_steps) != instrument.TOTAL_STEPS
            or int(schedule.plateau_end) != instrument.PLATEAU_END
            or int(schedule.warmup) != instrument.WARMUP_STEPS):
        raise AssertionError(
            "the trajectory run must use the 20,000-step schedule and stop the "
            f"loop early; got total_steps={schedule.total_steps} "
            f"plateau_end={schedule.plateau_end} warmup={schedule.warmup}")


def run_one(
    name: str,
    *,
    size: str,
    seed: int,
    learning_rate: float,
    corpus,
    device: str,
    out_dir: pathlib.Path,
    vocab_size: int,
    sets,
    steps: int,
    probe_steps: frozenset,
    checkpoint_steps: frozenset,
) -> dict:
    net = instrument.build_net(size, seed, device, vocab_size)
    store = instrument.checkpoint_store()
    loop = instrument.build_loop(
        net=net, corpus=corpus, learning_rate=learning_rate, device=device,
        precision_ctx=BF16, checkpoint_store=store,
    )
    _assert_schedule_is_the_long_one(loop)
    # Same line as `train_grid.py`: without it every seed sees the identical
    # batch ORDER, and the prefix this run claims to be would not be one.
    loop.set_rng_state(np.random.default_rng(seed).bit_generator.state)

    record = instrument.loop_record(loop, net)
    print(f"[start] {name} params={record['parameters']} lr={learning_rate} steps={steps}",
          flush=True)

    points = [trajectory.probe(net, sets, device, 0)]
    print(f"[{name}] step 0 " + _line(points[-1]), flush=True)

    def on_progress(snapshot) -> None:
        if snapshot.step in checkpoint_steps:
            store.save(out_dir / "checkpoints" / f"{name}_step{snapshot.step}.pt",
                       net, loop.optimizer, None, int(snapshot.step),
                       {"name": name, "step": int(snapshot.step)})
        if snapshot.step in probe_steps:
            points.append(trajectory.probe(net, sets, device, snapshot.step))
            if snapshot.step % PROGRESS_EVERY == 0:
                print(f"[{name}] step {snapshot.step} loss {snapshot.loss:.4f} "
                      + _line(points[-1]), flush=True)

    started = time.time()
    segment = loop.run_segment(steps=steps, on_progress=on_progress)
    elapsed = time.time() - started
    curve = [float(v) for v in segment.loss_curve]

    result = {
        "preregistration_id": PREREGISTRATION_ID,
        "name": name, "size": size, "seed": seed,
        "learning_rate": learning_rate,
        "steps_requested": steps,
        "steps_used": int(segment.steps_used),
        "ran_to_budget": int(segment.steps_used) == steps,
        "substituted_zero_losses": sum(1 for value in curve if value == 0.0),
        "schedule": {"total_steps": instrument.TOTAL_STEPS,
                     "plateau_end": instrument.PLATEAU_END,
                     "warmup": instrument.WARMUP_STEPS,
                     "note": "the long schedule, with the loop stopped early"},
        # `curve[::100]`, NOT `curve[99::100]`: `train_grid.py` stores the
        # grid's curve with that exact slice, and section 7 compares the two
        # positionally. A different slice here puts this run's step 100 beside
        # the grid's step 1 and reports a 2.8 disagreement that is an index,
        # not a trajectory. See section 12.
        "training_loss_curve_every_100": curve[::100],
        "trajectory": points,
        "wall_seconds": elapsed,
        "corpus": corpus.path,
        "vocab_size": vocab_size,
        "objects": record,
    }
    del net, loop
    torch.cuda.empty_cache()
    return result


def _line(point: dict) -> str:
    return " ".join(
        f"{name}={row['pooled']['u_scene_accuracy']:.3f}"
        for name, row in point["sets"].items())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retrain one arm's nine cells with an in-flight behavioural probe.")
    parser.add_argument("--root", type=pathlib.Path, required=True,
                        help="the arm directory holding `corpus/` and `training/`")
    args = parser.parse_args(argv)

    root = args.root
    corpus_dir = root / "corpus"
    grid_dir = root / "training"
    out_dir = root / "trajectory"
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    corpus_manifest = json.loads((corpus_dir / "manifest.json").read_text())
    vocab_size = int(corpus_manifest["vocab_size"])
    arm = corpus_manifest.get("arm", "arm_observed")
    grid_manifest = json.loads((grid_dir / "manifest.json").read_text())
    learning_rate = float(grid_manifest["learning_rate_chosen"])
    print(f"[arm] {arm} vocab {vocab_size} lr {learning_rate} (read back, not recalibrated)",
          flush=True)

    if not torch.cuda.is_available():
        print("no CUDA device; this lane trains on the GPU only", file=sys.stderr)
        return 2
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    width = instrument.STREAM_WIDTH
    print("[probe] building the three frozen probe sets", flush=True)
    sets = trajectory.build_sets(corpus_dir, width)
    manifest_path = out_dir / "probe_manifest.json"
    manifest = {
        "preregistration_id": PREREGISTRATION_ID,
        "arm": arm,
        "vocab_size": vocab_size,
        "learning_rate": learning_rate,
        "learning_rate_source": str(grid_dir / "manifest.json"),
        "base_steps": trajectory.BASE_STEPS,
        "extended_steps": trajectory.EXTENDED_STEPS,
        "schedule_steps": list(trajectory.SCHEDULE),
        "extension_schedule_steps": list(trajectory.EXTENSION_SCHEDULE),
        "checkpoint_steps": list(trajectory.CHECKPOINT_STEPS),
        "extension_threshold": trajectory.EXTENSION_THRESHOLD,
        "wrong_floor": trajectory.WRONG_FLOOR,
        "prefix_tolerance": trajectory.PREFIX_TOLERANCE,
        "test_block": "not opened",
        "sets": [probe_set.manifest() for probe_set in sets],
    }
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=True, sort_keys=True))
    print(f"[probe] {' '.join(f'{s.name}={len(s)}' for s in sets)} -> {manifest_path}",
          flush=True)

    print("[load] training stream", flush=True)
    training = stream_mod.SceneStream(corpus_dir / "training.jsonl", width,
                                      instrument.BATCH_SIZE)

    base_probe = frozenset(trajectory.SCHEDULE)
    extended_probe = base_probe | frozenset(trajectory.EXTENSION_SCHEDULE)
    for size in instrument.SIZES:
        for seed in instrument.SEEDS:
            name = f"{size}_seed{seed}"
            result_path = out_dir / f"{name}.json"
            if result_path.exists():
                print(f"[skip] {name} already has a trajectory", flush=True)
                continue
            result = run_one(
                name, size=size, seed=seed, learning_rate=learning_rate,
                corpus=training, device=device, out_dir=out_dir,
                vocab_size=vocab_size, sets=sets,
                steps=trajectory.BASE_STEPS, probe_steps=base_probe,
                checkpoint_steps=frozenset(trajectory.CHECKPOINT_STEPS),
            )
            decision = trajectory.needs_extension(result["trajectory"])
            result["extension"] = decision
            if decision["extend"]:
                # Section 6: re-run from step 0 rather than resume, so no
                # segment-boundary state can differ from the un-extended run.
                print(f"[extend] {name} -> {trajectory.EXTENDED_STEPS} steps, from zero",
                      flush=True)
                extended = run_one(
                    name, size=size, seed=seed, learning_rate=learning_rate,
                    corpus=training, device=device, out_dir=out_dir,
                    vocab_size=vocab_size, sets=sets,
                    steps=trajectory.EXTENDED_STEPS, probe_steps=extended_probe,
                    checkpoint_steps=frozenset(trajectory.EXTENDED_CHECKPOINT_STEPS),
                )
                extended["extension"] = dict(decision, rerun_from_zero=True)
                extended["base_run_wall_seconds"] = result["wall_seconds"]
                result = extended

            grid_result_path = grid_dir / f"{name}.json"
            if grid_result_path.exists():
                reference = json.loads(grid_result_path.read_text())
                result["prefix_check"] = trajectory.prefix_check(
                    result["training_loss_curve_every_100"],
                    reference["loss_curve_every_100"])
                result["prefix_reference"] = str(grid_result_path)
            result_path.write_text(
                json.dumps(result, indent=1, ensure_ascii=True, sort_keys=True))
            check = result.get("prefix_check", {})
            print(f"[done] {name} in {result['wall_seconds']:.0f}s "
                  f"prefix_max_delta={check.get('max_abs_delta')} "
                  f"extended={decision['extend']}", flush=True)

    print("[trajectory] complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
