"""Unit tests for ``SamplingGenerator`` (faz11-12 plan §4 item 3).

Determinism is tested on tiny FIXED nets whose logits are a pure
function of the input, so every expectation below is exact.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.core.interfaces.inference import SamplingSpec
from evolutionai.inference.generate import (
    SamplingGenerator,
    _banned_ngram_completions,
)

VOCAB = 16


class _NextTokenNet(torch.nn.Module):
    """Deterministic LM: strongly prefers ``(last_token + 1) % vocab``."""

    def __init__(self, vocab: int = VOCAB) -> None:
        super().__init__()
        self.vocab = vocab
        self.seen_widths: list[int] = []

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        self.seen_widths.append(int(tokens.shape[1]))
        batch, seq = tokens.shape
        logits = torch.zeros(batch, seq, self.vocab)
        for b in range(batch):
            for s in range(seq):
                logits[b, s, (int(tokens[b, s]) + 1) % self.vocab] = 10.0
        return logits


class _FixedLogitsNet(torch.nn.Module):
    """Ignores the input: always the same last-position logits."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self._logits = torch.tensor(logits, dtype=torch.float32)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, seq = tokens.shape
        return self._logits.expand(batch, seq, -1).clone()


def _gen(net: torch.nn.Module, **kwargs) -> SamplingGenerator:
    kwargs.setdefault("max_seq_len", 32)
    return SamplingGenerator(net=net, **kwargs)


@pytest.mark.unit
def test_greedy_follows_argmax_chain() -> None:
    gen = _gen(_NextTokenNet())
    out = gen.generate(
        [1],
        spec=SamplingSpec(
            max_new_tokens=5, temperature=0.0, no_repeat_ngram=0,
        ),
    )
    assert out == [2, 3, 4, 5, 6]


@pytest.mark.unit
def test_same_seed_reproduces_stochastic_output() -> None:
    spec = SamplingSpec(max_new_tokens=8, temperature=1.0, seed=7)
    a = _gen(_NextTokenNet()).generate([1], spec=spec)
    b = _gen(_NextTokenNet()).generate([1], spec=spec)
    assert a == b


@pytest.mark.unit
def test_top_k_one_equals_greedy() -> None:
    greedy = _gen(_NextTokenNet()).generate(
        [1],
        spec=SamplingSpec(
            max_new_tokens=5, temperature=0.0, no_repeat_ngram=0,
        ),
    )
    topk1 = _gen(_NextTokenNet()).generate(
        [1],
        spec=SamplingSpec(
            max_new_tokens=5, temperature=1.0, top_k=1,
            top_p=1.0, no_repeat_ngram=0, seed=3,
        ),
    )
    assert topk1 == greedy


@pytest.mark.unit
def test_no_repeat_ngram_bans_seen_completion() -> None:
    # The net always prefers token 3 (logit 10) with runner-up 4
    # (logit 9). With a bigram ban, the second 3 is blocked.
    logits = [0.0] * VOCAB
    logits[3] = 10.0
    logits[4] = 9.0
    gen = _gen(_FixedLogitsNet(logits))
    out = gen.generate(
        [3],
        spec=SamplingSpec(
            max_new_tokens=2, temperature=0.0, no_repeat_ngram=2,
            repetition_penalty=1.0,  # isolate the ngram ban from the penalty
        ),
    )
    # Step 1: prompt [3] -> 3 allowed (no earlier bigram) -> 3.
    # Step 2: trailing prefix (3,) matches ids[0:1]; completion 3 is
    # banned -> the runner-up 4 wins.
    assert out == [3, 4]


@pytest.mark.unit
def test_repetition_penalty_downweights_seen_token() -> None:
    # Net always prefers token 3 (logit 10) with runner-up 4 (logit 8).
    # Greedy with no penalty repeats 3 forever; a penalty of 1.5 divides
    # the seen 3's logit (10 -> 6.67) so once 3 is in the context the
    # unseen 4 (logit 8) overtakes it.
    logits = [0.0] * VOCAB
    logits[3] = 10.0
    logits[4] = 8.0
    base = _gen(_FixedLogitsNet(logits)).generate(
        [3],
        spec=SamplingSpec(
            max_new_tokens=3, temperature=0.0, no_repeat_ngram=0,
            repetition_penalty=1.0,
        ),
    )
    assert base == [3, 3, 3]  # no penalty: loops on the argmax
    penalized = _gen(_FixedLogitsNet(logits)).generate(
        [3],
        spec=SamplingSpec(
            max_new_tokens=3, temperature=0.0, no_repeat_ngram=0,
            repetition_penalty=1.5,
        ),
    )
    # Step 1: 3 seen -> 10/1.5=6.67 < 8 -> pick 4. Step 2: {3,4} seen ->
    # 6.67 vs 8/1.5=5.33 -> 3 wins again. Alternates instead of looping.
    assert penalized[0] == 4 and 3 in penalized


@pytest.mark.unit
def test_nucleus_keeps_dominant_token_only() -> None:
    logits = [0.0] * VOCAB
    logits[5] = 12.0  # softmax mass ~1.0 at token 5
    gen = _gen(_FixedLogitsNet(logits))
    out = gen.generate(
        [1],
        spec=SamplingSpec(
            max_new_tokens=6, temperature=1.0, top_p=0.5,
            no_repeat_ngram=0, seed=11,
        ),
    )
    assert out == [5] * 6


@pytest.mark.unit
def test_context_is_cropped_to_max_seq_len() -> None:
    net = _NextTokenNet()
    gen = SamplingGenerator(net=net, max_seq_len=4)
    gen.generate(
        list(range(10)),
        spec=SamplingSpec(max_new_tokens=3, temperature=0.0),
    )
    assert net.seen_widths == [4, 4, 4]


@pytest.mark.unit
def test_eos_stops_early_and_is_returned() -> None:
    gen = SamplingGenerator(net=_NextTokenNet(), max_seq_len=32, eos_id=4)
    out = gen.generate(
        [1],
        spec=SamplingSpec(
            max_new_tokens=50, temperature=0.0, no_repeat_ngram=0,
        ),
    )
    assert out == [2, 3, 4]


@pytest.mark.unit
def test_empty_prompt_rejected() -> None:
    with pytest.raises(ValueError):
        _gen(_NextTokenNet()).generate([])


@pytest.mark.unit
def test_generate_restores_training_mode() -> None:
    net = _NextTokenNet()
    net.train()
    _gen(net).generate([1], spec=SamplingSpec(max_new_tokens=1))
    assert net.training is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_new_tokens": 0},
        {"top_k": -1},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"no_repeat_ngram": -2},
        {"repetition_penalty": 0.5},
    ],
)
def test_sampling_spec_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SamplingSpec(**kwargs)


@pytest.mark.unit
def test_banned_ngram_helper_exact_semantics() -> None:
    # History: 1 2 9 1 2 -- trailing prefix (1, 2) matched earlier at
    # index 0, whose completion was 9.
    assert _banned_ngram_completions([1, 2, 9, 1, 2], 3) == {9}
    # n = 0 disables; short history yields nothing.
    assert _banned_ngram_completions([1, 2], 0) == set()
    assert _banned_ngram_completions([1], 3) == set()
