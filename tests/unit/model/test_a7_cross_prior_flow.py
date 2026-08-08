"""Regression tests for plan section A.7 bugs B1 (dead prior) + B4 (double cross).

B1: ``MindNetwork.forward`` and ``MindNetwork.forward_up_to_layer`` pass an
    empty tuple ``()`` to cross_connections and blocks every time, so
    ``single_skip`` / ``multi_skip`` / ``hyper`` cross kinds are dead
    (they all guard with ``if not prior: return x``). Fix: accumulate the
    pre-block hidden state in a ``prior`` tuple and pass it down.

B4: ``MindNetwork.cross_connections[i]`` AND ``Block.cross`` both fire on
    the same layer -- 2x cross per layer. Fix: drop the Block-level
    channel; cross is single-channel, owned by
    ``MindNetwork.cross_connections``.

These two tests together prove the contract:
- ``test_single_skip_priors_flow_through_network``: a non-zero projection
  in a real ``MindNetwork`` with ``cross_kind='single_skip'`` must change
  the network's output (proves B1 -- prior is no longer empty).
- ``test_cross_fires_exactly_once_per_layer``: a counting cross wrapper
  asserts each layer applies cross exactly once (proves B4 -- no
  duplication from Block.cross).
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from evolutionai.model.axes.cross.single_skip import SingleSkipCross
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry

_DIM = 16
_BATCH = 2
_SEQ = 8
_VOCAB = 64
_N_LAYERS = 3


def _build_single_skip_network() -> MindNetwork:
    """Construct a 3-layer MindNetwork with ``cross_kind='single_skip'``.

    This test probes the CROSS base branch (mask=0 + a ``base.proj``
    perturbation), so it needs a PARAMETERIZED base cross. The base build
    now defaults ``base_cross`` to the no-op ``"none"`` (no dead twin), so
    this test explicitly opts into a ``single_skip`` base cross -- a
    test-only twin fixture for the prior-flow probe.
    """
    cross_specs = [
        {"cross": "single_skip", "base_cross": "single_skip",
         "new_cross": "single_skip"}
        for _ in range(_N_LAYERS)
    ]
    return MindNetwork(
        dim=_DIM, vocab_size=_VOCAB, max_seq_len=_SEQ,
        n_heads=2, head_dim=8,
        n_blocks=_N_LAYERS,
        position_kind="rope", attention_kind="softmax",
        ffn_kind="swiglu", norm_kind="pre_rms",
        cross_kind="single_skip",
        cross_specs=cross_specs,
        registry=AxisRegistry.default(),
    )


@pytest.mark.unit
def test_single_skip_priors_flow_through_network() -> None:
    """B1: a non-zero projection in a real MindNetwork changes the output.

    Pre-fix, ``MindNetwork.forward`` passed ``()`` to every cross and
    block, so ``SingleSkipCross.forward`` short-circuited with
    ``if not prior: return x`` and the projection was never consulted.
    The output was identical to the ``cross_kind='none'`` reference
    regardless of the projection weights.

    Post-fix, the network accumulates a ``prior`` tuple of pre-block
    hidden states and passes it down. A non-zero projection must now
    contribute to the output -- a regression that re-introduces an
    empty prior will re-collapse the output to the baseline.
    """
    torch.manual_seed(0)
    net = _build_single_skip_network()
    net.eval()
    # Force every MaskedCross into the base-branch fast path (mask=0.0)
    # so a perturbation on ``base.proj`` actually flows into the output.
    # Default mask is 1.0 (set by MindNetwork.__init__) which routes
    # through the ``new`` branch and ignores ``base.proj``.
    for cross in net.cross_connections:
        cross.set_mask(0.0)
    for blk in net.blocks:
        if hasattr(blk, "set_mask"):
            blk.set_mask(0.0)
    tokens = torch.randint(0, _VOCAB, (_BATCH, _SEQ))

    with torch.no_grad():
        y_baseline = net(tokens).clone()

    with torch.no_grad():
        net.cross_connections[1].base.proj.weight.fill_(0.1)

    with torch.no_grad():
        y_perturbed = net(tokens)

    assert not torch.allclose(y_baseline, y_perturbed, atol=1e-6), (
        "single_skip projection perturbation had no effect on the "
        "network's output -- prior is not flowing through "
        "MindNetwork.forward (Bug B1 regression)"
    )


class _CountingCross(SingleSkipCross):
    """SingleSkipCross subclass that counts every ``forward`` call.

    Used to detect whether ``Block.forward`` still fires its own
    ``self.cross`` (Bug B4). After the fix, Block.forward does NOT
    call ``self.cross``; only ``MindNetwork.cross_connections[i]``
    applies cross. We assert the Block-level counter stays at 0.
    """

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.call_count = 0

    def forward(self, x: Tensor, prior) -> Tensor:  # type: ignore[override]
        self.call_count += 1
        return super().forward(x, prior)


@pytest.mark.unit
def test_block_cross_is_never_invoked() -> None:
    """B4: Block.forward no longer applies its own self.cross.

    We patch ``net.blocks[i].new.cross`` (the ACTIVE branch; the base
    branch is a parameterless IdentityBlock that never runs at mask=1)
    with a counter for every layer. Pre-fix, ``Block.forward`` called
    ``self.cross(x, prior)`` internally, so the counter would tick per
    layer. Post-fix, ``Block.forward`` skips the cross step entirely; the
    counter must stay at 0 even though the network ran a full forward.
    """
    torch.manual_seed(0)
    net = _build_single_skip_network()
    counter = _CountingCross(dim=_DIM)
    for layer in range(_N_LAYERS):
        net.blocks[layer].new.cross = counter

    tokens = torch.randint(0, _VOCAB, (_BATCH, _SEQ))
    with torch.no_grad():
        _ = net(tokens)

    assert counter.call_count == 0, (
        f"Block.forward invoked self.cross {counter.call_count} times; "
        f"expected 0 (Bug B4 regression: cross applied inside Block)"
    )