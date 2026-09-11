"""The triple split, checked over the whole space rather than sampled.

24,576 triples is small enough to enumerate, and a split that is disjoint on a
sample and overlapping on one triple is a leak that would never be found again
once a model has trained on it.
"""
from __future__ import annotations

import itertools

import pytest


@pytest.mark.unit
def test_the_four_block_sets_partition_the_modulus(corpus):
    sets = [
        corpus.TRAIN_BLOCKS,
        corpus.CALIBRATION_BLOCKS,
        corpus.DEV_BLOCKS,
        corpus.TEST_BLOCKS,
    ]
    union = set().union(*sets)
    assert union == set(range(corpus.BLOCK_MODULUS)), "the block sets must cover every residue"
    for a, b in itertools.combinations(sets, 2):
        assert not (a & b), f"block sets {sorted(a)} and {sorted(b)} overlap"


@pytest.mark.unit
def test_every_triple_lands_in_exactly_one_split(corpus):
    sets = {
        "train": corpus.TRAIN_BLOCKS,
        "calibration": corpus.CALIBRATION_BLOCKS,
        "dev": corpus.DEV_BLOCKS,
        "test": corpus.TEST_BLOCKS,
    }
    counted = {name: 0 for name in sets}
    total = 0
    for agent in range(corpus.AGENTS):
        for relation in range(corpus.RELATIONS):
            for obj in range(corpus.OBJECTS):
                block = corpus.block_of(agent, relation, obj)
                hits = [name for name, blocks in sets.items() if block in blocks]
                assert len(hits) == 1, f"({agent},{relation},{obj}) landed in {hits}"
                counted[hits[0]] += 1
                total += 1
    assert total == corpus.AGENTS * corpus.RELATIONS * corpus.OBJECTS == 24_576
    # 24,576 is not divisible by 20, so the residue classes cannot be equal and
    # an exact-fraction assertion would be asserting a falsehood. What the rule
    # actually promises is near-uniformity: for a fixed (agent, relation) the
    # object index covers 64 values over 20 residues, so every class gets 3 or
    # 4 from each of the 384 pairs.
    mean = total / corpus.BLOCK_MODULUS
    for block in range(corpus.BLOCK_MODULUS):
        size = sum(
            1
            for agent in range(corpus.AGENTS)
            for relation in range(corpus.RELATIONS)
            for obj in range(corpus.OBJECTS)
            if corpus.block_of(agent, relation, obj) == block
        )
        assert abs(size - mean) <= mean * 0.01, f"block {block} holds {size} of {total}"
    for name, share in (("train", 0.80), ("calibration", 0.05), ("dev", 0.05), ("test", 0.10)):
        assert abs(counted[name] / total - share) <= 0.005, (
            f"{name} holds {counted[name] / total:.6f} of the triple space, not ~{share}"
        )


@pytest.mark.unit
def test_no_symbol_is_confined_to_one_split(corpus):
    """`gcd(13, 20) = 1` is the reason; this is the reason measured.

    If an agent had no test-block triple, `novel_combination` could never query
    it and the condition would silently exclude part of the vocabulary.
    """
    sets = {
        "train": corpus.TRAIN_BLOCKS,
        "calibration": corpus.CALIBRATION_BLOCKS,
        "dev": corpus.DEV_BLOCKS,
        "test": corpus.TEST_BLOCKS,
    }
    for agent in range(corpus.AGENTS):
        for relation in range(corpus.RELATIONS):
            reached = {
                name
                for obj in range(corpus.OBJECTS)
                for name, blocks in sets.items()
                if corpus.block_of(agent, relation, obj) in blocks
            }
            assert reached == set(sets), (
                f"agent {agent} with relation {relation} reaches only {sorted(reached)}"
            )
