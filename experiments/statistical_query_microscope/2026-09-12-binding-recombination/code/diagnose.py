"""The dev-only diagnosis of `exploratory_dev_diagnosis.md`. Reads no test byte.

It loads the dev distributions that were frozen during Delivery 3 and scores
the section 9.3 candidates plus `key_union` against them. Every number it emits
is exploratory. None of them is a gate, and the accuracies are not even reported
as measurements: in this corpus every query's ground-truth accuracy is a
constant of the distractor structure, which the record says and the tests
assert.
"""

from __future__ import annotations

import argparse
import collections
import json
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
    candidates = importlib.import_module(f"{PACKAGE_NAME}.candidates")
    instrument = importlib.import_module(f"{PACKAGE_NAME}.instrument")
    measure = importlib.import_module(f"{PACKAGE_NAME}.measure")
    stream_mod = importlib.import_module(f"{PACKAGE_NAME}.stream")
else:
    from . import corpus as C
    from . import candidates, instrument, measure
    from . import stream as stream_mod

import numpy as np

RECORD_ID = "binding_recombination_dev_diagnosis"
TOP_K = 3


def _lane() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def agreement_with(distribution: dict, model_top1: int) -> float:
    """Expected top-1 agreement under section 9's uniform tie rule."""
    best = max(distribution.values())
    winners = [agent for agent, weight in distribution.items() if weight == best]
    return (1.0 / len(winners)) if model_top1 in winners else 0.0


def total_variation(distribution: dict, model_view, agents) -> float:
    return 0.5 * sum(
        abs(distribution.get(agent, 0.0) - float(model_view[at]))
        for at, agent in enumerate(agents)
    )


def diagnose(probs, records) -> dict:
    per_cell = collections.defaultdict(lambda: {
        "n": 0, "n_wrong": 0,
        "union_overlap": 0.0, "union_exact": 0, "union_mass": 0.0,
        "top3_has_truth": 0, "others_in_union": 0, "others_counted": 0,
        "distractor_share_of_wrong_mass": 0.0,
        "wrong_on_relation_distractor": 0, "wrong_on_object_distractor": 0,
        "wrong_on_neither": 0,
        "query": collections.defaultdict(lambda: {
            "tv": 0.0, "agree": 0.0, "agree_wrong": 0.0, "empty": 0,
        }),
    })

    for at, record in enumerate(records):
        cell = (record["condition"], record["facts_per_scene"], record["distance"])
        agents = [fact[0] for fact in record["facts"]]
        tokens = stream_mod.scene_agent_tokens(record)
        view = measure._scene_view(probs[at], tokens)
        order = np.argsort(-view, kind="stable")
        model_top1 = agents[int(order[0])]
        model_top3 = {agents[int(i)] for i in order[:TOP_K]}
        truth = record["queried"][0]
        wrong = model_top1 != truth

        bucket = per_cell[cell]
        bucket["n"] += 1
        bucket["n_wrong"] += int(wrong)

        union = set(candidates.union_agents(record))
        bucket["union_overlap"] += len(model_top3 & union)
        bucket["union_exact"] += int(model_top3 == union)
        bucket["union_mass"] += float(
            sum(view[at2] for at2, agent in enumerate(agents) if agent in union))
        # The floor this file first used -- a uniform random 3-subset -- is the
        # WRONG null, and using it made a null result look positive. The model's
        # top-3 holds the truth almost always and the truth is always in the
        # union, so one of the three slots is spoken for before anything is
        # learned. What is actually open to measurement is whether the OTHER two
        # slots fall in the union more often than the 2 of F-1 that chance gives.
        # The same confound as the top-3 slots, in the continuous metric: the
        # mass on the union contains the mass on the truth, so an accurate model
        # scores high on it for no structural reason. What is open to
        # measurement is how the NON-truth mass splits -- the two distractors
        # against the F-3 agents that match neither half of the query.
        truth_mass = float(sum(
            view[at2] for at2, agent in enumerate(agents) if agent == truth))
        elsewhere = 1.0 - truth_mass
        if elsewhere > 1e-12:
            bucket["distractor_share_of_wrong_mass"] += float(sum(
                view[at2] for at2, agent in enumerate(agents)
                if agent in union and agent != truth)) / elsewhere

        if truth in model_top3:
            bucket["top3_has_truth"] += 1
            bucket["others_in_union"] += len((model_top3 - {truth}) & (union - {truth}))
            bucket["others_counted"] += len(model_top3 - {truth})

        if wrong:
            by_relation, by_object = candidates.distractors(record)
            if model_top1 == by_relation:
                bucket["wrong_on_relation_distractor"] += 1
            elif model_top1 == by_object:
                bucket["wrong_on_object_distractor"] += 1
            else:
                bucket["wrong_on_neither"] += 1

        for query_id in candidates.QUERY_IDS:
            distribution, empty = candidates.QUERIES[query_id](record, agents)
            row = bucket["query"][query_id]
            row["tv"] += total_variation(distribution, view, agents)
            hit = agreement_with(distribution, model_top1)
            row["agree"] += hit
            row["empty"] += int(empty)
            if wrong:
                row["agree_wrong"] += hit

    out = {}
    for cell, bucket in per_cell.items():
        n, wrong_n = bucket["n"], bucket["n_wrong"]
        facts_per_scene = cell[1]
        out[measure._cell_name(cell)] = {
            "n": n,
            "n_model_wrong": wrong_n,
            "top3_union_overlap": bucket["union_overlap"] / n,
            "top3_union_overlap_chance_unconditional": TOP_K * 3 / facts_per_scene,
            "top3_contains_truth": bucket["top3_has_truth"] / n,
            "top3_union_overlap_given_truth_chance": 1.0 + 4.0 / (facts_per_scene - 1),
            "other_slots_in_union": (
                bucket["others_in_union"] / bucket["others_counted"]
            ) if bucket["others_counted"] else None,
            "other_slots_in_union_chance": 2.0 / (facts_per_scene - 1),
            "top3_equals_union": bucket["union_exact"] / n,
            "model_mass_on_union": bucket["union_mass"] / n,
            "model_mass_on_union_chance": 3 / facts_per_scene,
            "distractor_share_of_non_truth_mass": bucket["distractor_share_of_wrong_mass"] / n,
            "distractor_share_of_non_truth_mass_chance": 2.0 / (facts_per_scene - 1),
            "wrong_on_relation_distractor": (
                bucket["wrong_on_relation_distractor"] / wrong_n) if wrong_n else None,
            "wrong_on_object_distractor": (
                bucket["wrong_on_object_distractor"] / wrong_n) if wrong_n else None,
            "wrong_on_either_distractor": (
                (bucket["wrong_on_relation_distractor"]
                 + bucket["wrong_on_object_distractor"]) / wrong_n) if wrong_n else None,
            "wrong_on_either_distractor_chance": 2 / (facts_per_scene - 1),
            "wrong_on_neither": (bucket["wrong_on_neither"] / wrong_n) if wrong_n else None,
            "queries": {
                query_id: {
                    "tv": row["tv"] / n,
                    "agreement": row["agree"] / n,
                    "agreement_model_wrong": (row["agree_wrong"] / wrong_n) if wrong_n else None,
                    "empty_match": row["empty"] / n,
                }
                for query_id, row in bucket["query"].items()
            },
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The dev-only asymmetry diagnosis.")
    parser.add_argument("--root", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    lane = _lane()
    root = args.root if args.root is not None else lane / "results"
    corpus_dir = root / "corpus"
    results_dir = root / "training"
    frozen_dir = results_dir / "frozen"

    print("[load] dev records", flush=True)
    dev = stream_mod.SceneStream(
        corpus_dir / "dev.jsonl", instrument.MAX_SEQ_LEN,
        instrument.BATCH_SIZE, keep_records=True)

    corpus_manifest = json.loads((corpus_dir / "manifest.json").read_text())
    report = {
        "record_id": RECORD_ID,
        "arm": corpus_manifest.get("arm", "arm_observed"),
        "relations_active": corpus_manifest["config"]["relations"],
        "objects_active": corpus_manifest["config"]["objects"],
        "fact_order": corpus_manifest["config"]["fact_order"],
        "vocab_size": corpus_manifest["vocab_size"],
        "status": "exploratory; not a gate; test block not read",
        "top_k": TOP_K,
        "construction_constants": {
            "key_relation_size": 2, "key_object_size": 2, "key_union_size": 3,
            "truth_in_union": 1.0,
            "note": "accuracy of every query here is fixed by the distractor "
                    "structure and is not reported as a measurement",
        },
        "models": {},
    }

    for size in instrument.SIZES:
        for seed in instrument.SEEDS:
            name = f"{size}_seed{seed}"
            frozen = frozen_dir / f"{name}_dev.npz"
            if not frozen.exists():
                report["models"][name] = {"status": "no frozen dev output"}
                continue
            probs = np.load(frozen)["probs"]
            report["models"][name] = diagnose(probs, dev.records)
            gated = [k for k in report["models"][name]
                     if k.startswith("novel_combination") and not k.endswith("d0")]
            overlap = sum(report["models"][name][k]["top3_union_overlap"] for k in gated) / len(gated)
            print(f"[diagnose] {name} mean top3-union overlap over gated cells {overlap:.3f}",
                  flush=True)

    (results_dir / "dev_diagnosis.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=True, sort_keys=True))
    print("[diagnose] complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
