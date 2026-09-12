"""Freeze what each model says, then read G1 off the dev block.

Nothing here scores a structural candidate and nothing here computes an
imitation metric: total variation, model-wrong agreement and pair-response
match belong to the next delivery, and this file does not import them. The
five shortcut ACCURACIES of section 9.1 are computed because G1 is defined as
`model_accuracy - best_shortcut_accuracy` and a gate cannot be read without the
number it subtracts.

The test block is opened only if G1 passes, and when it is opened it is dumped
for all nine cells in one pass -- freezing is not scoring, and a second
"open the test set" event is exactly what a pre-registration exists to prevent.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys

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
    C = importlib.import_module(f"{PACKAGE_NAME}.corpus")
    instrument = importlib.import_module(f"{PACKAGE_NAME}.instrument")
    shortcuts = importlib.import_module(f"{PACKAGE_NAME}.shortcuts")
    stream_mod = importlib.import_module(f"{PACKAGE_NAME}.stream")
else:
    from . import corpus as C
    from . import instrument, shortcuts
    from . import stream as stream_mod

import numpy as np
import torch

GATED_DISTANCES = (2, 5)
GATED_CONDITION = "novel_combination"
ACCURACY_MARGIN = 0.25
PAIR_FLIP_FLOOR = 0.80
SEEDS_REQUIRED = 2
SCORING_BATCH = 256


def _lane() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def _cell_of(record) -> tuple:
    return (record["condition"], record["facts_per_scene"], record["distance"])


def _cell_name(cell) -> str:
    condition, facts_per_scene, distance = cell
    return f"{condition}/F{facts_per_scene}/d{distance}"


def freeze(net, stream, device: str) -> np.ndarray:
    """The full U-full distribution at the `=>` position, one row per example."""
    rows = np.asarray([stream_mod.target_row(r) for r in stream.records])
    out = np.empty((len(stream), int(net.lm_head.weight.shape[0])), dtype=np.float32)
    net.eval()
    with torch.no_grad():
        for start in range(0, len(stream), SCORING_BATCH):
            stop = min(start + SCORING_BATCH, len(stream))
            x = torch.as_tensor(
                np.asarray(stream.x[start:stop]), device=device, dtype=torch.long)
            logits = net(x)
            picked = logits[torch.arange(stop - start, device=device),
                            torch.as_tensor(rows[start:stop], device=device)]
            out[start:stop] = torch.softmax(picked.float(), dim=-1).cpu().numpy()
    return out


def _scene_view(probs_row, agent_tokens):
    """U-scene: the U-full row restricted to the scene's agents and renormalised."""
    mass = np.asarray([probs_row[token] for token in agent_tokens], dtype=np.float64)
    total = float(mass.sum())
    return mass / total if total > 0.0 else np.full(len(agent_tokens), 1.0 / len(agent_tokens))


def model_metrics(probs, records) -> dict:
    """Per cell, in both universes. Reported; only two of these feed G1."""
    per_cell = collections.defaultdict(lambda: {
        "n": 0, "u_scene_correct": 0.0, "u_full_top1": 0, "u_full_top3": 0,
        "u_full_top5": 0, "nll_sum": 0.0, "rank_sum": 0,
    })
    pairs = collections.defaultdict(dict)
    for at, record in enumerate(records):
        cell = _cell_of(record)
        row = probs[at]
        truth = record["target"]
        agents = stream_mod.scene_agent_tokens(record)
        view = _scene_view(row, agents)
        winner = agents[int(np.argmax(view))]

        bucket = per_cell[cell]
        bucket["n"] += 1
        bucket["u_scene_correct"] += float(winner == truth)
        order = np.argsort(-row, kind="stable")
        rank = int(np.where(order == truth)[0][0]) + 1
        bucket["rank_sum"] += rank
        bucket["u_full_top1"] += int(rank <= 1)
        bucket["u_full_top3"] += int(rank <= 3)
        bucket["u_full_top5"] += int(rank <= 5)
        bucket["nll_sum"] += -math.log(max(float(row[truth]), 1e-300))

        pairs[(cell, record["pair_id"])][record["member"]] = (winner, truth)

    flips = collections.Counter()
    both = collections.Counter()
    for (cell, _pair_id), members in pairs.items():
        if len(members) != 2:
            continue
        (first, first_truth), (second, second_truth) = members[0], members[1]
        flips[cell] += int(first != second)
        both[cell] += int(first == first_truth and second == second_truth)
        flips[(cell, "n")] += 1

    out = {}
    for cell, bucket in per_cell.items():
        n = bucket["n"]
        pair_n = flips[(cell, "n")]
        out[_cell_name(cell)] = {
            "n": n,
            "chance_u_scene": 1.0 / cell[1],
            "u_scene_accuracy": bucket["u_scene_correct"] / n,
            "u_full_top1": bucket["u_full_top1"] / n,
            "u_full_top3": bucket["u_full_top3"] / n,
            "u_full_top5": bucket["u_full_top5"] / n,
            "u_full_nll": bucket["nll_sum"] / n,
            "u_full_mean_rank": bucket["rank_sum"] / n,
            "pairs": pair_n,
            "pair_flip": (flips[cell] / pair_n) if pair_n else float("nan"),
            "pair_correct": (both[cell] / pair_n) if pair_n else float("nan"),
        }
    return out


def shortcut_metrics(records, tables) -> dict:
    per_cell = collections.defaultdict(lambda: collections.defaultdict(float))
    counts = collections.Counter()
    for record in records:
        cell = _cell_of(record)
        agents = [fact[0] for fact in record["facts"]]
        answer = record["queried"][0]
        counts[cell] += 1
        for query_id in shortcuts.QUERY_IDS:
            per_cell[cell][query_id] += shortcuts.expected_top1(
                shortcuts.QUERIES[query_id](record, agents, tables), answer)
    return {
        _cell_name(cell): {
            query_id: total / counts[cell] for query_id, total in row.items()
        }
        for cell, row in per_cell.items()
    }


def _gated_cells(records) -> list:
    seen = []
    for record in records:
        cell = _cell_of(record)
        if cell[0] == GATED_CONDITION and cell[2] in GATED_DISTANCES and cell not in seen:
            seen.append(cell)
    return sorted(seen)


def pooled_model(probs, records, cells) -> dict:
    keep = [at for at, r in enumerate(records) if _cell_of(r) in cells]
    merged = model_metrics(probs[keep], [records[at] for at in keep])
    # `model_metrics` keys by cell, so pooling is a weighted fold over its rows
    # rather than a second traversal with a second chance to disagree with it.
    total = sum(entry["n"] for entry in merged.values())
    pairs = sum(entry["pairs"] for entry in merged.values())
    return {
        "n": total,
        "pairs": pairs,
        "u_scene_accuracy": sum(e["u_scene_accuracy"] * e["n"] for e in merged.values()) / total,
        "pair_flip": sum(e["pair_flip"] * e["pairs"] for e in merged.values()) / pairs,
        "pair_correct": sum(e["pair_correct"] * e["pairs"] for e in merged.values()) / pairs,
        "u_full_nll": sum(e["u_full_nll"] * e["n"] for e in merged.values()) / total,
    }


def pooled_shortcuts(records, tables, cells) -> dict:
    slim = [r for r in records if _cell_of(r) in cells]
    per_query = collections.Counter()
    for record in slim:
        agents = [fact[0] for fact in record["facts"]]
        answer = record["queried"][0]
        for query_id in shortcuts.QUERY_IDS:
            per_query[query_id] += shortcuts.expected_top1(
                shortcuts.QUERIES[query_id](record, agents, tables), answer)
    return {query_id: total / len(slim) for query_id, total in per_query.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze dev outputs and read G1.")
    parser.add_argument("--root", type=pathlib.Path, default=None)
    parser.add_argument(
        "--dev-only", action="store_true",
        help="stop after G1 and never open the test block, whatever G1 says; "
             "the vocabulary control runs this way in every arm",
    )
    args = parser.parse_args(argv)
    lane = _lane()
    root = args.root if args.root is not None else lane / "results"
    corpus_dir = root / "corpus"
    results_dir = root / "training"
    frozen_dir = results_dir / "frozen"
    frozen_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        print("no CUDA device; this lane measures on the GPU only", file=sys.stderr)
        return 2
    device = "cuda"
    width = instrument.STREAM_WIDTH
    vocab_size = int(json.loads((corpus_dir / "manifest.json").read_text())["vocab_size"])

    manifest_path = results_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    store = instrument.checkpoint_store()

    print("[load] dev", flush=True)
    dev = stream_mod.SceneStream(
        corpus_dir / "dev.jsonl", width, instrument.BATCH_SIZE, keep_records=True)
    print("[load] training tables for the shortcut bases", flush=True)
    tables = shortcuts.TrainingTables.from_file(corpus_dir / "training.jsonl")

    cells = _gated_cells(dev.records)
    dev_shortcuts = shortcut_metrics(dev.records, tables)
    dev_shortcuts_pooled = pooled_shortcuts(dev.records, tables, cells)

    report = {
        "gated_cells": [_cell_name(cell) for cell in cells],
        "accuracy_margin": ACCURACY_MARGIN,
        "pair_flip_floor": PAIR_FLIP_FLOOR,
        "seeds_required": SEEDS_REQUIRED,
        "shortcut_accuracy_dev": dev_shortcuts,
        "shortcut_accuracy_dev_pooled": dev_shortcuts_pooled,
        "suffix_backoff_levels": "4 and 3 select the same training rows; `?` is a grammar constant",
        "cells": {},
    }

    for size in instrument.SIZES:
        for seed in instrument.SEEDS:
            name = f"{size}_seed{seed}"
            checkpoint = results_dir / "checkpoints" / f"{name}.pt"
            if not checkpoint.exists():
                report["cells"][name] = {"status": "no checkpoint; the cell did not train"}
                continue
            net = instrument.build_net(size, seed, device, vocab_size)
            store.load(checkpoint, net)
            probs = freeze(net, dev, device)
            np.savez_compressed(frozen_dir / f"{name}_dev.npz", probs=probs)

            per_cell = model_metrics(probs, dev.records)
            pooled = pooled_model(probs, dev.records, cells)
            best_shortcut = max(dev_shortcuts_pooled, key=dev_shortcuts_pooled.get)
            margin = pooled["u_scene_accuracy"] - dev_shortcuts_pooled[best_shortcut]
            per_cell_gate = {}
            for cell in cells:
                key = _cell_name(cell)
                best_here = max(dev_shortcuts[key], key=dev_shortcuts[key].get)
                per_cell_gate[key] = {
                    "best_shortcut": best_here,
                    "best_shortcut_accuracy": dev_shortcuts[key][best_here],
                    "margin": per_cell[key]["u_scene_accuracy"] - dev_shortcuts[key][best_here],
                    "pair_flip": per_cell[key]["pair_flip"],
                    "passes": bool(
                        per_cell[key]["u_scene_accuracy"] - dev_shortcuts[key][best_here]
                        >= ACCURACY_MARGIN
                        and per_cell[key]["pair_flip"] >= PAIR_FLIP_FLOOR
                    ),
                }
            report["cells"][name] = {
                "status": "measured",
                "dev_per_cell": per_cell,
                "dev_pooled": pooled,
                "pooled_best_shortcut": best_shortcut,
                "pooled_best_shortcut_accuracy": dev_shortcuts_pooled[best_shortcut],
                "pooled_margin": margin,
                "pooled_pair_flip": pooled["pair_flip"],
                "g1_pooled": bool(margin >= ACCURACY_MARGIN
                                  and pooled["pair_flip"] >= PAIR_FLIP_FLOOR),
                "g1_per_cell": per_cell_gate,
                "frozen_dev": f"frozen/{name}_dev.npz",
            }
            print(f"[dev] {name} acc={pooled['u_scene_accuracy']:.4f} "
                  f"flip={pooled['pair_flip']:.4f} margin={margin:+.4f} "
                  f"g1={report['cells'][name]['g1_pooled']}", flush=True)
            del net
            torch.cuda.empty_cache()

    by_size = {}
    for size in instrument.SIZES:
        passed = sum(
            1 for seed in instrument.SEEDS
            if report["cells"].get(f"{size}_seed{seed}", {}).get("g1_pooled")
        )
        by_size[size] = {"seeds_passing": passed, "passes": passed >= SEEDS_REQUIRED}
    report["g1_by_size"] = by_size
    report["g1"] = any(entry["passes"] for entry in by_size.values())
    (results_dir / "g1.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=True, sort_keys=True))
    print(f"[G1] {report['g1']} {by_size}", flush=True)

    if args.dev_only or not report["g1"]:
        why = ("the run was asked for dev only" if args.dev_only
               else "G1 did not pass at any size")
        print(f"[test] not opened: {why}", flush=True)
        manifest["g1"] = report["g1"]
        manifest["test_opened"] = False
        manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=True, sort_keys=True))
        return 0

    del dev
    print("[load] test -- G1 passed, the block is opened once", flush=True)
    test = stream_mod.SceneStream(
        corpus_dir / "test.jsonl", width, instrument.BATCH_SIZE, keep_records=True)
    frozen = {}
    for size in instrument.SIZES:
        for seed in instrument.SEEDS:
            name = f"{size}_seed{seed}"
            checkpoint = results_dir / "checkpoints" / f"{name}.pt"
            if not checkpoint.exists():
                continue
            net = instrument.build_net(size, seed, device, vocab_size)
            store.load(checkpoint, net)
            probs = freeze(net, test, device)
            path = frozen_dir / f"{name}_test.npz"
            np.savez_compressed(path, probs=probs)
            frozen[name] = {"file": f"frozen/{name}_test.npz", "rows": int(probs.shape[0])}
            print(f"[test] {name} frozen {probs.shape}", flush=True)
            del net
            torch.cuda.empty_cache()

    manifest["g1"] = report["g1"]
    manifest["g1_by_size"] = by_size
    manifest["test_opened"] = True
    manifest["frozen_test"] = frozen
    manifest["frozen_dev"] = {
        name: entry["frozen_dev"]
        for name, entry in report["cells"].items() if "frozen_dev" in entry
    }
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=True, sort_keys=True))
    print("[measure] complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
