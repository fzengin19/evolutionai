"""Fixed validation stream tests (base plan F0-10).

The saturation rule needs a deterministic eval: same 40 batches every
eval, definition (seed + window starts) persisted instead of tensors,
byte-identical re-materialisation after a resume, and identical loss on
back-to-back evals.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from evolutionai.core.types.kuark import KuarkConfig
from evolutionai.data.corpus import CorpusError, MemmapCorpus
from evolutionai.model.builder import ModelBuilder
from evolutionai.training.fixed_val_stream import FixedValStream
from evolutionai.training.losses import CrossEntropyLoss

_VOCAB = 256
_SEQ = 32


@pytest.fixture
def dev_corpus(tmp_path):
    rng = np.random.default_rng(7)
    tokens = rng.integers(0, _VOCAB, size=20_000).astype(np.uint16)
    path = tmp_path / "dev.bin"
    tokens.tofile(path)
    corpus = MemmapCorpus(path, vocab_size=_VOCAB)
    corpus.set_seq_len(_SEQ)
    return corpus


@pytest.mark.unit
def test_batch_from_starts_is_deterministic_and_bounded(dev_corpus) -> None:
    starts = np.array([0, 5, dev_corpus.max_window_start()])
    x1, y1 = dev_corpus.batch_from_starts(starts)
    x2, y2 = dev_corpus.batch_from_starts(starts)
    assert np.array_equal(x1, x2) and np.array_equal(y1, y2)
    assert np.array_equal(x1[:, 1:], y1[:, :-1])  # next-token contract
    with pytest.raises(CorpusError):
        dev_corpus.batch_from_starts(np.array([dev_corpus.max_window_start() + 1]))


@pytest.mark.unit
def test_same_stream_across_two_iterations(dev_corpus) -> None:
    stream = FixedValStream.create(dev_corpus, n_batches=5, batch_size=3, seed=11)
    first = [(x.copy(), y.copy()) for x, y in stream.batches()]
    second = list(stream.batches())
    assert len(first) == 5
    for (x1, y1), (x2, y2) in zip(first, second):
        assert x1.shape == (3, _SEQ)
        assert np.array_equal(x1, x2) and np.array_equal(y1, y2)


@pytest.mark.unit
def test_definition_round_trip_is_small_and_byte_identical(dev_corpus) -> None:
    stream = FixedValStream.create(dev_corpus, n_batches=40, batch_size=8, seed=0)
    payload = stream.payload()
    # The definition is a few KB -- never the tensors (40*8*2048 tokens
    # would be megabytes; the indices are what gets checkpointed).
    assert len(json.dumps(payload)) < 64_000
    rebuilt = FixedValStream.from_payload(dev_corpus, payload)
    for (x1, y1), (x2, y2) in zip(stream.batches(), rebuilt.batches()):
        assert np.array_equal(x1, x2) and np.array_equal(y1, y2)


@pytest.mark.unit
def test_from_payload_refuses_geometry_mismatch(dev_corpus) -> None:
    stream = FixedValStream.create(dev_corpus, n_batches=2, batch_size=2, seed=0)
    payload = stream.payload()
    bad = dict(payload)
    bad["seq_len"] = _SEQ * 2
    with pytest.raises(ValueError, match="seq_len"):
        FixedValStream.from_payload(dev_corpus, bad)


@pytest.mark.unit
def test_back_to_back_evals_return_identical_loss_on_gpu(dev_corpus) -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for real-flow eval determinism")
    torch.manual_seed(0)
    cfg = KuarkConfig(
        n_layers=2, dim=64, n_heads=1, head_dim=64,
        vocab_size=_VOCAB, max_seq_len=_SEQ,
    )
    net = ModelBuilder().build(cfg).to("cuda")
    net.train()  # evaluate() must handle a training-mode net and restore it
    stream = FixedValStream.create(dev_corpus, n_batches=4, batch_size=2, seed=3)
    loss_fn = CrossEntropyLoss()
    a = stream.evaluate(net, loss_fn=loss_fn, device="cuda")
    b = stream.evaluate(net, loss_fn=loss_fn, device="cuda")
    assert a == b
    assert net.training  # mode restored
    assert np.isfinite(a) and a > 0.0
