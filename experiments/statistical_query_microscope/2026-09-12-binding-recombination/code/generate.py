"""Emit the corpus and the manifest that describes it.

The lane directory begins with a digit and the module directory is called
`code/`, which is also a standard-library module name. So the package is loaded
from its path under an unambiguous name rather than by putting the lane root on
`sys.path` -- the same device `tests/conftest.py` uses, and for the same reason.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import sys

PACKAGE_NAME = "binding_microscope"

if __package__ in (None, ""):  # script form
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
    C = importlib.import_module(f"{PACKAGE_NAME}.corpus")
    S = importlib.import_module(f"{PACKAGE_NAME}.serialize")
else:
    from . import corpus as C
    from . import serialize as S

PREREGISTRATION_ID = "binding_recombination_prereg_d"
GENERATOR_NAME = "binding_recombination_generator"

EVALUATION_SPLITS = ("dev", "test")
CONDITIONS = ("seen", "novel_combination")


def _sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hash() -> str:
    """What produced the data, to the byte."""
    here = pathlib.Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in sorted(p.name for p in here.glob("*.py")):
        digest.update(name.encode())
        digest.update((here / name).read_bytes())
    return digest.hexdigest()


def _stream(handle, scenes) -> int:
    written = 0
    for scene in scenes:
        handle.write(S.dumps(scene))
        handle.write("\n")
        written += 1
    return written


def generate(out_dir: pathlib.Path, config: C.GeneratorConfig) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    draw = C.Draw(config.seed)
    tallies: dict[str, C.Tally] = {}
    counts: dict[str, int] = {}
    answer_seen: collections.Counter[int] = collections.Counter()
    object_seen: collections.Counter[int] = collections.Counter()
    relation_seen: collections.Counter[int] = collections.Counter()
    distinct_queried: dict[str, set] = collections.defaultdict(set)

    def note_training(scene: C.Scene) -> None:
        answer_seen[scene.answer] += 1
        for _, relation, obj in scene.facts:
            object_seen[obj] += 1
            relation_seen[relation] += 1

    # --- the unpaired streams: training and calibration ---------------------
    for name, total, is_training in (
        ("training", config.training_scenes, True),
        ("calibration_training", config.calibration_training_scenes, False),
        ("calibration_holdout", config.calibration_holdout_scenes, False),
    ):
        tally = C.Tally(requested=total)
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            written = 0
            for n in range(total):
                facts_per_scene, distance = config.cells[n % len(config.cells)]
                try:
                    if is_training:
                        one, _ = C.build_scene(
                            draw, config, "training", "seen", facts_per_scene,
                            distance, n, tally, paired=False,
                        )
                    else:
                        one = _calibration_scene(
                            draw, config, facts_per_scene, distance, n, tally
                        )
                except C.SceneRejected:
                    tally.abandoned += 1
                    continue
                if is_training:
                    note_training(one)
                handle.write(S.dumps(one))
                handle.write("\n")
                written += 1
        counts[name] = written
        tallies[name] = tally

    # --- the paired evaluation cells ---------------------------------------
    for split in EVALUATION_SPLITS:
        path = out_dir / f"{split}.jsonl"
        written = 0
        with path.open("w", encoding="utf-8") as handle:
            for condition in CONDITIONS:
                for facts_per_scene, distance in config.cells:
                    key = f"{split}/{condition}/F{facts_per_scene}/d{distance}"
                    tally = C.Tally(requested=config.pairs_per_evaluation_cell)
                    made = 0
                    n = 0
                    while made < config.pairs_per_evaluation_cell:
                        n += 1
                        try:
                            one, two = C.build_scene(
                                draw, config, split, condition, facts_per_scene,
                                distance, made, tally, paired=True,
                            )
                        except C.SceneRejected:
                            tally.abandoned += 1
                            if tally.abandoned > _abandon_ceiling(config):
                                raise SystemExit(
                                    f"[generator] {key}: abandoned {tally.abandoned} "
                                    f"attempts, above the frozen ceiling. This is a "
                                    f"design defect, not a thin cell."
                                )
                            continue
                        assert two is not None
                        written += _stream(handle, (one, two))
                        distinct_queried[key].add(one.queried)
                        made += 1
                    counts[key] = made * 2
                    tallies[key] = tally
        counts[split] = written

    manifest = {
        "preregistration_id": PREREGISTRATION_ID,
        "generator": GENERATOR_NAME,
        "generator_source_sha256": _source_hash(),
        "config": config.as_manifest(),
        "vocab_size": C.VOCAB_SIZE,
        "counts": counts,
        "tallies": {k: v.as_manifest() for k, v in tallies.items()},
        "distinct_queried_triples": {k: len(v) for k, v in sorted(distinct_queried.items())},
        "symbol_floor": {
            "required": config.symbol_floor,
            "min_agent_as_answer": min(answer_seen.get(a, 0) for a in range(C.AGENTS)),
            "min_object_in_training": min(object_seen.get(o, 0) for o in range(C.OBJECTS)),
            "min_relation_in_training": min(relation_seen.get(r, 0) for r in range(C.RELATIONS)),
        },
        "files": {},
    }
    for path in sorted(out_dir.glob("*.jsonl")):
        manifest["files"][path.name] = {
            "sha256": _sha256_of(path),
            "bytes": path.stat().st_size,
        }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def _abandon_ceiling(config: C.GeneratorConfig) -> int:
    return int(config.pairs_per_evaluation_cell * config.max_abandoned_share)


def _calibration_scene(
    draw: C.Draw,
    config: C.GeneratorConfig,
    facts_per_scene: int,
    distance: int,
    n: int,
    tally: C.Tally,
) -> C.Scene:
    """Calibration queries come from the calibration block, unpaired.

    It is a real block, not a slice of train, so no optimizer decision is taken
    on data a gate is later computed on.
    """
    for _ in range(config.max_scene_attempts):
        tally.scene_attempts += 1
        try:
            one, _ = C.attempt_scene(
                draw, config, "calibration", "calibration", facts_per_scene,
                distance, n, tally, False, C.CALIBRATION_BLOCKS,
            )
            return one
        except C.SceneRejected:
            continue
    raise C.SceneRejected("no calibration scene within the attempt bound")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit the binding corpus and its manifest.")
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--training-scenes", type=int, default=None)
    args = parser.parse_args(argv)
    config = C.GeneratorConfig()
    if args.training_scenes is not None:
        config = C.GeneratorConfig(training_scenes=args.training_scenes)
    manifest = generate(args.out, config)
    print(json.dumps({k: manifest[k] for k in ("counts", "symbol_floor")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
