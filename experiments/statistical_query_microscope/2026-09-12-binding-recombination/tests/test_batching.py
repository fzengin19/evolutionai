"""The batch a model is trained on must carry the answer where the reader looks.

One index out of step here is invisible everywhere else: the loss still falls,
the grammar is still learned, and every frozen distribution is read off the
wrong row. So the claim is asserted against the generated records themselves
rather than against a rebuilt example.
"""
from __future__ import annotations

import json

import pytest

from binding_microscope import stream as stream_mod


def _sample(corpus_dir, name, limit=400):
    with open(corpus_dir / name) as handle:
        for at, line in enumerate(handle):
            if at >= limit:
                return
            yield json.loads(line)


@pytest.mark.integration
def test_the_target_row_carries_the_answer(corpus_dir, padding, corpus):
    for record in _sample(corpus_dir, "dev.jsonl"):
        x, y = padding.padded_example(record["tokens"], corpus.GeneratorConfig().max_seq_len)
        row = stream_mod.target_row(record)
        assert y[row] == record["target"], "the answer is not at target_position - 1"
        assert x[row] == corpus.ARROW, "the row read is not the one after `=>`"
        assert record["target"] in stream_mod.scene_agent_tokens(record)


@pytest.mark.integration
def test_no_target_position_reads_past_the_scene(corpus_dir, padding, corpus):
    width = corpus.GeneratorConfig().max_seq_len
    for record in _sample(corpus_dir, "test.jsonl"):
        _, y = padding.padded_example(record["tokens"], width)
        real = len(record["tokens"])
        assert all(value == padding.IGNORE for value in y[real - 1:]), (
            "a target after the last real token is not masked"
        )
        assert all(value != padding.IGNORE for value in y[: real - 1]), (
            "a real position was masked out of the loss"
        )


@pytest.mark.integration
def test_the_stream_adapter_gives_the_loop_what_it_asks_for(corpus_dir, corpus, tmp_path):
    """`TrainLoopImpl` needs `batch_size` and `random_batch(n, rng)`. That is all."""
    numpy = pytest.importorskip("numpy")
    small = tmp_path / "small.jsonl"
    with open(corpus_dir / "dev.jsonl") as handle:
        small.write_text("".join(next(handle) for _ in range(64)))

    width = corpus.GeneratorConfig().max_seq_len
    one = stream_mod.SceneStream(small, width, batch_size=8, keep_records=True)
    assert len(one) == 64
    assert one.x.shape == (64, width - 1) and one.y.shape == (64, width - 1)

    x, y = one.random_batch(one.batch_size, numpy.random.default_rng(0))
    assert x.shape == (8, width - 1) and y.shape == (8, width - 1)

    seen = sum(len(batch) for batch, _ in one.ordered_batches(7))
    assert seen == 64, "an ordered pass must see every example exactly once"

    record = one.records[0]
    row = stream_mod.target_row(record)
    assert int(one.y[0][row]) == record["target"]


@pytest.mark.integration
def test_the_trimmed_width_holds_every_scene_and_changes_nothing(corpus_dir, padding):
    """Width 38 is the exact minimum, and the columns it drops are all pad."""
    from binding_microscope import instrument

    width = instrument.STREAM_WIDTH
    widest = 0
    for record in _sample(corpus_dir, "dev.jsonl", limit=40_000):
        tokens = record["tokens"]
        widest = max(widest, len(tokens))
        narrow_x, narrow_y = padding.padded_example(tokens, width)
        wide_x, wide_y = padding.padded_example(tokens, 64)
        assert wide_x[:len(narrow_x)] == narrow_x
        assert wide_y[:len(narrow_y)] == narrow_y
        assert all(t == padding.IGNORE for t in wide_y[len(narrow_y):])
    assert widest == width, "the width is not the longest scene"
