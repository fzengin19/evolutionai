"""G0 on the corpus that will actually be trained on, and what the shortcuts do to it.

`preregistration_c.md` section 10 says G0 runs "on every split" before anything
else. The Delivery 2 suite ran it on freshly generated scenes; this runs it on
the bytes the grid reads, which is the only version of the claim that protects
a training run.

The shortcut properties here are arithmetic, not results. Two of them are
positive controls the contract names, and one of them the contract does not
name and this file is where it was found.
"""
from __future__ import annotations

import collections
import itertools
import json

import pytest


def _records(corpus_dir, name, limit=None):
    with open(corpus_dir / name) as handle:
        for line in itertools.islice(handle, limit):
            yield json.loads(line)


@pytest.fixture(scope="module")
def tables(corpus_dir, shortcuts):
    """Built from a slice of the training stream: these claims do not need all of it."""
    built = shortcuts.TrainingTables()
    for record in _records(corpus_dir, "training.jsonl", 20_000):
        agent, relation, obj = record["queried"]
        built.add(relation, obj, agent)
    return built


@pytest.mark.integration
@pytest.mark.parametrize("split", ["dev.jsonl", "test.jsonl", "calibration_holdout.jsonl"])
def test_g0_holds_on_the_corpus_that_will_be_trained_on(corpus_dir, oracle, serializer, split):
    flips = collections.Counter()
    answers = {}
    for record in _records(corpus_dir, split):
        scene = serializer.from_record(record)
        present = oracle.scene_agents(scene)
        selected = oracle.key_exact(scene)
        assert len(selected) == 1, "the queried key is not unique; the generator is broken"
        assert oracle.top_one(selected, present) == scene.answer
        if record["pair_id"] >= 0:
            key = (record["condition"], record["facts_per_scene"],
                   record["distance"], record["pair_id"])
            if key in answers:
                flips[answers[key] != scene.answer] += 1
            answers[key] = scene.answer
    if flips:
        assert flips[False] == 0, "a counterfactual pair did not change its answer"


@pytest.mark.integration
def test_recency_is_exact_at_distance_zero_and_not_beyond(corpus_dir, oracle, serializer):
    scored = collections.defaultdict(list)
    for record in _records(corpus_dir, "dev.jsonl"):
        scene = serializer.from_record(record)
        hit = oracle.top_one(oracle.recency(scene), oracle.scene_agents(scene)) == scene.answer
        scored[record["distance"]].append(hit)
    assert all(scored[0]), "G0: recency must be exactly 1.0 at distance 0"
    for distance in (2, 5):
        rate = sum(scored[distance]) / len(scored[distance])
        assert rate < 0.5, f"recency scored {rate} at distance {distance}; it should not"


@pytest.mark.integration
def test_presence_scores_exactly_one_over_f(corpus_dir, shortcuts, tables):
    """The chance floor is a property of the query, not an estimate of one."""
    for record in _records(corpus_dir, "dev.jsonl", 2_000):
        agents = [fact[0] for fact in record["facts"]]
        got = shortcuts.expected_top1(
            shortcuts.presence(record, agents, tables), record["queried"][0])
        assert got == pytest.approx(1.0 / record["facts_per_scene"])


@pytest.mark.integration
def test_position_is_a_second_positive_control_at_f6_d5(corpus_dir, shortcuts, tables):
    """`queried_at = F - 1 - d`, so `F=6, d=5` puts the query on the FIRST fact.

    The contract names `distance = 0` as the positive control for `recency` and
    excludes it from every gate. It does not name this one: at `F=6, d=5` the
    `position` shortcut is correct by construction, so `best_shortcut_accuracy`
    is 1.0 there and the per-cell G1 margin cannot be met whatever the model
    does. That is a property of the difficulty grid, and it is asserted here so
    the number is read as a control rather than as a model failure.
    """
    counts = collections.Counter()
    for record in _records(corpus_dir, "dev.jsonl"):
        agents = [fact[0] for fact in record["facts"]]
        hit = shortcuts.expected_top1(
            shortcuts.position(record, agents, tables), record["queried"][0])
        counts[(record["facts_per_scene"], record["distance"], hit == 1.0)] += 1

    degenerate = [key for key in counts if key[0] == 6 and key[1] == 5]
    assert all(key[2] for key in degenerate), "position is not exact at F=6, d=5"
    for facts_per_scene, distance in ((4, 2), (6, 2), (8, 2), (8, 5)):
        hits = counts.get((facts_per_scene, distance, True), 0)
        total = hits + counts.get((facts_per_scene, distance, False), 0)
        assert hits / total < 0.5, (
            f"position is unexpectedly strong at F={facts_per_scene}, d={distance}"
        )


@pytest.mark.integration
def test_every_shortcut_returns_a_distribution_over_the_scene(corpus_dir, shortcuts, tables):
    for record in _records(corpus_dir, "dev.jsonl", 500):
        agents = [fact[0] for fact in record["facts"]]
        for query_id in shortcuts.QUERY_IDS:
            distribution = shortcuts.QUERIES[query_id](record, agents, tables)
            assert set(distribution) <= set(agents), f"{query_id} left U-scene"
            assert sum(distribution.values()) == pytest.approx(1.0)
            assert all(weight >= 0.0 for weight in distribution.values())
