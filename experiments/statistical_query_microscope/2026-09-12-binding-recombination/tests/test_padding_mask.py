"""The padding identity the training delivery will rely on.

`preregistration_d.md` section 2. Scenes are 22, 30 or 38 tokens, so a padded
batch's loss is the TOKEN-WEIGHTED mean of the per-example losses, not their
arithmetic mean. Pre-registration C asserted the arithmetic mean, which would
have failed a correct implementation; this file asserts the identity that
actually holds, and asserts that the wrong one does not.

No model is built. The claim under test is about the loss reduction, not about
anything that has been trained.
"""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch", reason="the padding identity is a claim about torch's reduction")

IGNORE = -100


def _batch(corpus, serializer, small_config):
    """One scene per difficulty cell, so the batch really is ragged."""
    draw = corpus.Draw(3)
    tally = corpus.Tally()
    scenes = []
    for facts_per_scene, distance in small_config.cells:
        one, _ = corpus.build_scene(
            draw, small_config, "training", "seen", facts_per_scene,
            distance, 0, tally, paired=False,
        )
        scenes.append(list(one.tokens()))
    assert len({len(s) for s in scenes}) > 1, "a batch of equal lengths would not test anything"
    return scenes


def _pad(scenes, width, pad_id):
    """The recipe lives in `code/padding.py`; this only stacks it into tensors.

    It used to hold its own copy, which is how a training batch and a test's
    claim about one drift apart without either changing.
    """
    from binding_microscope.padding import padded_example

    rows = [padded_example(tokens, width, pad_id) for tokens in scenes]
    return (
        torch.tensor([x for x, _ in rows]),
        torch.tensor([y for _, y in rows]),
    )


@pytest.mark.integration
def test_padded_batch_loss_is_the_token_weighted_mean(corpus, serializer, small_config):
    scenes = _batch(corpus, serializer, small_config)
    width = small_config.max_seq_len
    generator = torch.Generator().manual_seed(5)
    weight = torch.randn(corpus.VOCAB_SIZE, corpus.VOCAB_SIZE, generator=generator)

    def logits_for(rows):
        return torch.nn.functional.one_hot(rows, corpus.VOCAB_SIZE).float() @ weight

    padded, targets = _pad(scenes, width, corpus.PAD)
    batch_loss = torch.nn.functional.cross_entropy(
        logits_for(padded).reshape(-1, corpus.VOCAB_SIZE),
        targets.reshape(-1),
        ignore_index=IGNORE,
        reduction="mean",
    )

    loss_sum = 0.0
    valid = 0
    per_example = []
    for tokens in scenes:
        rows = torch.tensor([tokens[:-1]])
        goal = torch.tensor([tokens[1:]])
        one = torch.nn.functional.cross_entropy(
            logits_for(rows).reshape(-1, corpus.VOCAB_SIZE),
            goal.reshape(-1),
            reduction="sum",
        )
        loss_sum += float(one)
        valid += goal.numel()
        per_example.append(float(one) / goal.numel())

    token_weighted = loss_sum / valid
    assert float(batch_loss) == pytest.approx(token_weighted, abs=1e-6), (
        "the padded batch loss must equal sum(loss_sum_i) / sum(valid_count_i)"
    )

    mean_of_means = sum(per_example) / len(per_example)
    assert float(batch_loss) != pytest.approx(mean_of_means, abs=1e-6), (
        "the arithmetic mean of per-example means is NOT the identity; a suite that "
        "asserts it would pass only on an equal-length batch"
    )


@pytest.mark.integration
def test_padding_contributes_no_gradient(corpus, serializer, small_config):
    """`ignore_index` is asserted through behaviour, not through its name.

    Changing what sits under the pad positions must not move the loss. A test
    that only checked the argument was passed would not notice a target tensor
    built one index out of step.
    """
    scenes = _batch(corpus, serializer, small_config)
    width = small_config.max_seq_len
    generator = torch.Generator().manual_seed(5)
    weight = torch.randn(corpus.VOCAB_SIZE, corpus.VOCAB_SIZE, generator=generator)

    def loss_of(pad_id):
        padded, targets = _pad(scenes, width, pad_id)
        logits = torch.nn.functional.one_hot(padded, corpus.VOCAB_SIZE).float() @ weight
        return float(torch.nn.functional.cross_entropy(
            logits.reshape(-1, corpus.VOCAB_SIZE),
            targets.reshape(-1),
            ignore_index=IGNORE,
            reduction="mean",
        ))

    assert loss_of(corpus.PAD) == pytest.approx(loss_of(corpus.AGENT_BASE), abs=1e-6), (
        "the loss moved when the padding token changed; padding is reaching the loss"
    )
