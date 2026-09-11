"""A record survives the round trip, and its three fields stay separable.

The failure this guards against is a reader that reconstructs the prefix by
slicing the token list at the wrong index and trains on its own answer. No
downstream metric would look wrong; the model would simply be perfect.
"""
from __future__ import annotations

import json

import pytest


@pytest.mark.unit
def test_a_scene_round_trips_through_a_json_line(corpus, serializer, small_config):
    draw = corpus.Draw(7)
    tally = corpus.Tally()
    one, two = corpus.build_scene(
        draw, small_config, "test", "novel_combination", 6, 2, 0, tally, paired=True
    )
    assert two is not None
    for scene in (one, two):
        line = serializer.dumps(scene)
        assert "\n" not in line
        back = serializer.loads(line)
        assert back == scene
        assert back.tokens() == scene.tokens()
        assert back.target_position == scene.target_position


@pytest.mark.unit
def test_prefix_target_position_and_target_agree_with_the_tokens(corpus, serializer, small_config):
    draw = corpus.Draw(11)
    tally = corpus.Tally()
    for facts_per_scene, distance in small_config.cells:
        one, _ = corpus.build_scene(
            draw, small_config, "training", "seen", facts_per_scene,
            distance, 0, tally, paired=False,
        )
        record = json.loads(serializer.dumps(one))
        tokens = record["tokens"]
        at = record["target_position"]
        assert record["prefix"] == tokens[:at], "the prefix must be the tokens before the target"
        assert record["target"] == tokens[at]
        assert at == 1 + 4 * facts_per_scene + 4
        assert len(tokens) == at + 1
        assert len(tokens) <= small_config.max_seq_len, "a scene must fit the sequence budget"
        assert record["target"] == corpus.agent_token(one.answer)
        assert corpus.is_agent(record["target"])
        assert corpus.PAD not in tokens, "padding is applied by the loader, never emitted here"


@pytest.mark.unit
def test_the_prefix_never_contains_the_answer_position(corpus, serializer, small_config):
    """The target is after the prefix, and the prefix ends with the arrow.

    A prefix that ended one token later would hand the answer to every query
    and to the model at once.
    """
    draw = corpus.Draw(13)
    tally = corpus.Tally()
    one, _ = corpus.build_scene(
        draw, small_config, "training", "seen", 8, 5, 0, tally, paired=False
    )
    record = json.loads(serializer.dumps(one))
    assert record["prefix"][-1] == corpus.ARROW
    assert len(record["prefix"]) == record["target_position"]
