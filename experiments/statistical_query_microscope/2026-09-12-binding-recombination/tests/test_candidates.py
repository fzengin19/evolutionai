"""The candidate queries, and the arithmetic that must never be read as a result.

`exploratory_dev_diagnosis.md` section 3 says which of these numbers are fixed
by the generator's distractor structure. This file asserts each of them, so that
a later reader who finds "the answer is always inside key_union" in a report can
see it was known to be a tautology before it was measured.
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


@pytest.mark.integration
def test_the_half_matches_have_the_size_the_config_fixes(corpus_dir):
    from binding_microscope import candidates

    for split in ("dev.jsonl", "test.jsonl"):
        for record in _records(corpus_dir, split, 4_000):
            relation = set(candidates.relation_matches(record))
            obj = set(candidates.object_matches(record))
            union = set(candidates.union_agents(record))
            assert len(relation) == 2 and len(obj) == 2
            assert len(union) == 3
            assert relation & obj == {record["queried"][0]}, (
                "the intersection must be exactly the answer; that is key_exact"
            )
            assert record["queried"][0] in union, "a tautology, asserted so it is not a finding"


@pytest.mark.integration
def test_both_distractors_are_named_and_distinct(corpus_dir):
    from binding_microscope import candidates

    for record in _records(corpus_dir, "dev.jsonl", 4_000):
        by_relation, by_object = candidates.distractors(record)
        assert by_relation is not None and by_object is not None
        assert by_relation != by_object
        assert record["queried"][0] not in (by_relation, by_object)


@pytest.mark.integration
def test_a_window_finds_the_key_exactly_when_the_distance_is_inside_it(corpus_dir):
    from binding_microscope import candidates

    seen = collections.Counter()
    for record in _records(corpus_dir, "dev.jsonl", 8_000):
        agents = [fact[0] for fact in record["facts"]]
        for width in (1, 2, 3):
            distribution, empty = candidates.key_window(record, agents, width)
            found = not empty
            assert found == (record["distance"] < width), (
                f"window {width} at distance {record['distance']} disagrees with the rule"
            )
            if found:
                assert distribution == {record["queried"][0]: 1.0}
            seen[(width, found)] += 1
    assert seen[(3, True)] and seen[(1, False)], "the test saw only one branch"


@pytest.mark.integration
def test_every_candidate_returns_a_distribution_over_the_scene(corpus_dir):
    from binding_microscope import candidates

    for record in _records(corpus_dir, "dev.jsonl", 500):
        agents = [fact[0] for fact in record["facts"]]
        for query_id in candidates.QUERY_IDS:
            distribution, _empty = candidates.QUERIES[query_id](record, agents)
            assert set(distribution) <= set(agents), f"{query_id} left U-scene"
            assert sum(distribution.values()) == pytest.approx(1.0)


@pytest.mark.integration
def test_total_variation_is_zero_against_a_query_repeated_as_the_model(corpus_dir):
    """The metric's own sanity: a distribution against itself is distance 0."""
    import numpy as np

    from binding_microscope import candidates, diagnose

    for record in _records(corpus_dir, "dev.jsonl", 200):
        agents = [fact[0] for fact in record["facts"]]
        distribution, _ = candidates.key_union(record, agents)
        view = np.asarray([distribution.get(agent, 0.0) for agent in agents])
        assert diagnose.total_variation(distribution, view, agents) == pytest.approx(0.0)


@pytest.mark.integration
def test_which_half_a_named_distractor_actually_shares():
    """The direction of the mechanism sentence, pinned on a hand-built scene.

    This is the one claim in this lane that a sign error would invert without
    changing any number: if the model's wrong pick shares the OBJECT, then the
    model held the object and lost the relation, not the other way round. The
    scene is written out here rather than taken from the corpus so the intended
    roles are visible in the source.
    """
    from binding_microscope import candidates

    #        agent  relation  object
    truth = (10, 3, 61)          # both halves match -> the answer
    same_relation = (17, 3, 5)   # relation matches, object does not
    same_object = (51, 0, 61)    # object matches, relation does not
    neither = (13, 4, 30)
    record = {
        "facts": [list(same_relation), list(same_object), list(neither), list(truth)],
        "queried": list(truth),
        "condition": "novel_combination", "facts_per_scene": 4, "distance": 0,
    }

    by_relation, by_object = candidates.distractors(record)
    assert by_relation == 17, "the relation-matching distractor is the one sharing r"
    assert by_object == 51, "the object-matching distractor is the one sharing o"
    assert record["facts"][0][1] == record["queried"][1]
    assert record["facts"][0][2] != record["queried"][2]
    assert record["facts"][1][2] == record["queried"][2]
    assert record["facts"][1][1] != record["queried"][1]


@pytest.mark.integration
def test_an_error_on_the_object_matcher_is_counted_as_one():
    """The whole chain: a model that always picks agent 51 is reported as
    wrong-on-the-object-distractor, which means it KEPT the object."""
    import numpy as np

    from binding_microscope import corpus as C
    from binding_microscope import diagnose

    truth, same_relation, same_object, neither = (10, 3, 61), (17, 3, 5), (51, 0, 61), (13, 4, 30)
    record = {
        "facts": [list(same_relation), list(same_object), list(neither), list(truth)],
        "queried": list(truth),
        "condition": "novel_combination", "facts_per_scene": 4, "distance": 0,
    }
    probs = np.full((1, C.VOCAB_SIZE), 1e-9, dtype=np.float32)
    probs[0, C.agent_token(51)] = 1.0

    out = diagnose.diagnose(probs, [record])["novel_combination/F4/d0"]
    assert out["n_model_wrong"] == 1
    assert out["wrong_on_object_distractor"] == 1.0
    assert out["wrong_on_relation_distractor"] == 0.0
