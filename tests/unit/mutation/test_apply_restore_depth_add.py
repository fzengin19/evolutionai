"""DepthAddOperator apply→absorb byte-exact round-trip (Phase 9.5b).

The other six operators (atom_swap, micro, duplicate,
depth_remove, depth_explorer, width_grow, topology) and their
``test_apply_restore_byte_exact`` round-trip suite are removed
in Phase 9.5b. ``DEPTH_ADD`` is the only surviving mutation
kind, so this file holds the depth_add-specific apply→absorb
identity check that the merged suite used to cover for every
operator.

The test mirrors the original assertion: after a
``DepthAddOperator().apply`` followed by ``.absorb``, the
network's logits on a held-out batch are byte-exact equal to
the pre-mutation logits (``DEPTH_ADD`` is committed at
apply-time; ``absorb`` is a no-op -- so the round-trip is
trivially identity).
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.core.types.descriptors import MutationDescriptor, MutationKind
from evolutionai.model.network import MindNetwork
from evolutionai.mutation.init.function_preserving import FunctionPreservingInit
from evolutionai.mutation.operators.depth_add import DepthAddOperator


DIM = 32
VOCAB_SIZE = 64
MAX_SEQ_LEN = 16
N_HEADS = 4
HEAD_DIM = DIM // N_HEADS


def _build_network() -> MindNetwork:
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(2)
    )
    cross_specs = tuple({"cross": "none"} for _ in range(2))
    return MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=2,
        block_specs=block_specs,
        cross_specs=cross_specs,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )


@pytest.mark.unit
def test_depth_add_apply_then_absorb_round_trips_forward() -> None:
    torch.manual_seed(0)
    net = _build_network()
    net.eval()

    tokens = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN))
    with torch.no_grad():
        y_before = net(tokens)

    handle = DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=1),
        FunctionPreservingInit(),
    )
    DepthAddOperator().absorb(net, handle)

    net.eval()
    with torch.no_grad():
        y_after = net(tokens)
    assert torch.equal(y_before, y_after)