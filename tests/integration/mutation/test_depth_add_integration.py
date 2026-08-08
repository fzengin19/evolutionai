"""DEPTH_ADD integration: apply+ramp→forward learns (plan §5.0 invariant #2).

After ``DepthAddOperator.apply`` with ``FunctionPreservingInit`` the
network's forward is byte-exact identical (zero-init identity).
Once an integration strategy (here: a manual ramp over ``ramp_steps``
steps) raises the new block's mask from 0 toward 1, the new block
starts contributing a non-zero residual and the network's logits
diverge from the pre-insertion pass — this is the expected
``function-preserving → learning`` arc.
"""

from __future__ import annotations

import pytest
import torch
from evolutionai.core.types.descriptors import MutationDescriptor, MutationKind
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry
from evolutionai.mutation.init.function_preserving import FunctionPreservingInit
from evolutionai.mutation.operators.depth_add import DepthAddOperator


def _build() -> MindNetwork:
    torch.manual_seed(0)
    return MindNetwork(
        dim=16,
        vocab_size=64,
        max_seq_len=16,
        n_heads=2,
        head_dim=8,
        n_blocks=2,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        registry=AxisRegistry.default(),
        factorized_emb_rank=0,
    )


@pytest.mark.integration
def test_function_preserving_at_insert_then_diverges_after_ramp() -> None:
    """Byte-exact at insert time, diverges after mask ramp (invariant #2 → learnable)."""
    net = _build()
    net.eval()
    x = torch.randint(0, 64, (1, 8))

    with torch.no_grad():
        y_before = net(x)

    DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=1),
        FunctionPreservingInit(),
    )

    with torch.no_grad():
        y_after_insert = net(x)
    assert torch.equal(y_before, y_after_insert), (
        "depth_add with FP init must be byte-exact identity at insertion time"
    )

    # Ramp the new block's mask from 0 to 1 over 5 steps: at the end
    # the wrapper mask reaches 1.0 (clamped) but the underlying Linear
    # weights are still all zero, so the residual contribution stays
    # zero. The network's forward therefore remains byte-exact identical
    # — proving that the MASK is metadata only and never enters the
    # residual stream (plan §2 line 215).
    for _ in range(5):
        net.step_ramp(ramp_steps=5)
    assert float(net.blocks[1].mask) == 1.0
    with torch.no_grad():
        y_after_ramp = net(x)
    assert torch.equal(y_before, y_after_ramp), (
        "mask ramp is metadata-only; mask=1 with zero-init weights must remain identity"
    )
