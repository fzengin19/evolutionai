"""What the generator promises about every example it emits.

The five pair invariants of `preregistration_c.md` section 4.2, the scene
constraints of its section 4, the cell counts, and the bound that makes the
donor search terminate.
"""
from __future__ import annotations

import collections
import json

import pytest


def _donor_agent_position(one: dict, two: dict) -> int:
    """Where the donor fact sits, read off the two members rather than assumed.

    The swap touches two facts; the queried one is known from `queried_at`, and
    this finds the other by asking which fact's agent moved.
    """
    for at, (left, right) in enumerate(zip(one["facts"], two["facts"])):
        if at != one["queried_at"] and left[0] != right[0]:
            return at * 4 + 1
    raise AssertionError("the pair swapped no donor fact")


def _records(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


@pytest.mark.integration
def test_every_scene_has_the_frozen_distractor_structure(emitted, corpus, small_config):
    out, _ = emitted
    for name in ("training.jsonl", "dev.jsonl", "test.jsonl", "calibration_training.jsonl"):
        for record in _records(out / name):
            facts = [tuple(f) for f in record["facts"]]
            agent_q, relation_q, object_q = record["queried"]
            assert len(facts) == record["facts_per_scene"]
            agents = [a for a, _, _ in facts]
            assert len(set(agents)) == len(agents), "the agents of a scene must be distinct"
            exact = [f for f in facts if f[1] == relation_q and f[2] == object_q]
            assert len(exact) == 1, "the queried key must occur exactly once"
            assert exact[0][0] == agent_q
            shares_relation = [f for f in facts if f[1] == relation_q and f[2] != object_q]
            shares_object = [f for f in facts if f[2] == object_q and f[1] != relation_q]
            assert len(shares_relation) == small_config.relation_distractors
            assert len(shares_object) == small_config.object_distractors
            assert facts[record["queried_at"]] == (agent_q, relation_q, object_q)
            assert record["queried_at"] == record["facts_per_scene"] - 1 - record["distance"]


@pytest.mark.integration
def test_the_counterfactual_pair_holds_all_five_invariants(emitted, corpus):
    """Token multiset, split condition, key uniqueness, distractor blocks, boundary."""
    out, _ = emitted
    for split in ("dev", "test"):
        pairs = collections.defaultdict(list)
        for record in _records(out / f"{split}.jsonl"):
            key = (record["condition"], record["facts_per_scene"],
                   record["distance"], record["pair_id"])
            pairs[key].append(record)
        assert pairs, f"{split} emitted no pairs"
        for key, members in pairs.items():
            assert len(members) == 2, f"{key} has {len(members)} members"
            one, two = sorted(members, key=lambda r: r["member"])

            # 1. identical PREFIX multisets -- no bag-of-tokens predictor survives.
            #
            # The prefix, not `tokens`: `tokens` ends with the answer, and the
            # answer is exactly what the swap changes, so the full sequences
            # cannot have equal multisets and must not. The invariant is about
            # what the predictor is allowed to read.
            assert collections.Counter(one["prefix"]) == collections.Counter(two["prefix"])
            assert one["prefix"] != two["prefix"], "a pair whose prefixes are equal tests nothing"
            # and the two sequences differ in exactly one position: the target
            assert len(one["tokens"]) == len(two["tokens"])
            differing = [
                at for at, (a, b) in enumerate(zip(one["tokens"], two["tokens"])) if a != b
            ]
            assert set(differing) == {
                one["queried_at"] * 4 + 1,          # the queried fact's agent
                _donor_agent_position(one, two),    # the donor fact's agent
                one["target_position"],             # the answer
            }, f"the pair differs at {differing}, which is not the swap" 

            # 2. both members' queried triples in the same split condition
            blocks = corpus.blocks_for(split, one["condition"])
            for member in (one, two):
                assert corpus.block_of(*member["queried"]) in blocks

            # 3. the queried key occurs exactly once in both
            for member in (one, two):
                _, relation_q, object_q = member["queried"]
                exact = [f for f in member["facts"] if f[1] == relation_q and f[2] == object_q]
                assert len(exact) == 1

            # 4. every distractor triple of both members lies in the train block
            for member in (one, two):
                for at, fact in enumerate(member["facts"]):
                    if at == member["queried_at"]:
                        continue
                    assert corpus.block_of(*fact) in corpus.TRAIN_BLOCKS, (
                        f"distractor {fact} is outside the train block"
                    )

            # 5. both members in the same split, and the targets really differ
            assert one["split"] == two["split"] == split
            assert one["target"] != two["target"], "the swap must change the answer"


@pytest.mark.integration
def test_every_cell_reached_its_requested_count(emitted, small_config):
    out, manifest = emitted
    wanted = small_config.pairs_per_evaluation_cell * 2
    cells = [k for k in manifest["counts"] if "/" in k]
    assert len(cells) == 2 * 2 * len(small_config.cells)
    for key in cells:
        assert manifest["counts"][key] == wanted, f"{key} emitted {manifest['counts'][key]}"


@pytest.mark.integration
def test_abandonment_is_reported_and_under_the_ceiling(emitted, small_config):
    _, manifest = emitted
    ceiling = small_config.pairs_per_evaluation_cell * small_config.max_abandoned_share
    for key, tally in manifest["tallies"].items():
        assert "abandoned" in tally, "abandonment must be reported even when it is zero"
        if "/" in key:
            assert tally["abandoned"] <= ceiling, f"{key} abandoned {tally['abandoned']}"


@pytest.mark.unit
def test_the_donor_search_terminates_when_no_donor_exists(corpus, small_config):
    """The bound is the contract, not an optimisation.

    An unbounded rejection loop would hang the generator on a design defect
    instead of reporting one, so the failure path is asserted directly.
    """
    draw = corpus.Draw(1)
    tally = corpus.Tally()
    with pytest.raises(corpus.SceneRejected):
        corpus._find_donor(
            draw, (0, 0, 0), frozenset(), small_config.max_donor_attempts, tally,
            small_config.relations, small_config.objects,
        )
    assert tally.donor_attempts == small_config.max_donor_attempts


@pytest.mark.integration
def test_no_evaluation_triple_was_ever_trained_on(emitted, corpus):
    """Split disjointness, measured on the emitted streams and not on the rule."""
    out, _ = emitted
    trained = set()
    for record in _records(out / "training.jsonl"):
        trained.update(tuple(f) for f in record["facts"])
    for record in _records(out / "calibration_training.jsonl"):
        trained.update(tuple(f) for f in record["facts"])
    assert trained, "the training stream is empty"
    for split in ("dev", "test"):
        for record in _records(out / f"{split}.jsonl"):
            if record["condition"] != "novel_combination":
                continue
            assert tuple(record["queried"]) not in trained, (
                f"{record['queried']} was queried on {split} and also appears in training"
            )


@pytest.mark.integration
def test_the_symbol_floor_is_measured_and_met(emitted, small_config):
    _, manifest = emitted
    floor = manifest["symbol_floor"]
    assert floor["required"] == small_config.symbol_floor
    for key in ("min_agent_as_answer", "min_object_in_training", "min_relation_in_training"):
        assert floor[key] >= small_config.symbol_floor, f"{key} is {floor[key]}"
