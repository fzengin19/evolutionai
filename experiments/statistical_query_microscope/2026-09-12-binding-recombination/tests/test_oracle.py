"""G0, with no model in the room.

`preregistration_c.md` section 10: `key_exact` must be exactly right, flip on
every pair and never match nothing; `recency` must be exactly right at distance
zero. None of these is a result. All four are arithmetic, which is precisely
why they detect a broken generator or a broken scorer -- the two things no
later measurement could tell apart from a broken model.
"""
from __future__ import annotations

import collections
import json

import pytest


def _records(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


@pytest.mark.integration
def test_key_exact_is_perfect_flips_on_every_pair_and_never_matches_nothing(
    emitted, corpus, oracle, serializer
):
    out, _ = emitted
    empty_match = 0
    checked = 0
    flips = collections.defaultdict(dict)
    for split in ("dev", "test"):
        for record in _records(out / f"{split}.jsonl"):
            scene = serializer.from_record(record)
            present = oracle.scene_agents(scene)
            selected = oracle.key_exact(scene)
            if not selected:
                empty_match += 1
                continue
            predicted = oracle.top_one(selected, present)
            assert predicted is not None, "the oracle's selection must be a singleton"
            assert predicted == scene.answer, (
                f"key_exact answered {predicted} where the answer is {scene.answer}"
            )
            key = (split, record["condition"], record["facts_per_scene"],
                   record["distance"], record["pair_id"])
            flips[key][record["member"]] = predicted
            checked += 1
    assert checked > 0
    assert empty_match == 0, f"key_exact matched nothing on {empty_match} examples"
    for key, members in flips.items():
        assert len(members) == 2, key
        assert members[0] != members[1], f"the oracle did not flip on pair {key}"


@pytest.mark.integration
def test_recency_is_exactly_right_at_distance_zero_and_not_beyond(emitted, oracle, serializer):
    """The positive control, and the check that it is actually controlling.

    `recency` scoring 1.0 at distance zero says the apparatus works. It scoring
    1.0 everywhere would say the distance axis is not doing anything, which is
    the same defect wearing the opposite sign.
    """
    out, _ = emitted
    right = collections.Counter()
    total = collections.Counter()
    for split in ("dev", "test"):
        for record in _records(out / f"{split}.jsonl"):
            scene = serializer.from_record(record)
            predicted = oracle.top_one(oracle.recency(scene), oracle.scene_agents(scene))
            total[record["distance"]] += 1
            if predicted == scene.answer:
                right[record["distance"]] += 1
    assert total[0] > 0
    assert right[0] == total[0], "recency must be exact at distance 0"
    for distance in total:
        if distance == 0:
            continue
        assert right[distance] < total[distance], (
            f"recency is never wrong at distance {distance}; the axis does nothing"
        )
