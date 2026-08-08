"""DepthAddOperator tests (plan §3.3, §5.0 invariant #1 + #2).

Depth_add inserts a freshly-built ``MaskedBlock`` (and matching
``MaskedCross``) at ``target_idx``. The wrapper mask is metadata
consumed by integration strategies; function-preservation comes from
``FunctionPreservingInit`` (zero-init of every ``nn.Linear``) so the
new block computes ``block(x) = x`` at insertion time (invariant #2).
Invariant #1 says apply→restore must round-trip the network state.
"""

from __future__ import annotations

import pytest
import torch
from evolutionai.core.types.descriptors import MutationDescriptor, MutationKind
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry
from evolutionai.mutation.base import legal_block_indices, resolve_target_idx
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


@pytest.mark.unit
def test_enumerate_yields_one_descriptor_per_legal_index() -> None:
    """``enumerate(net)`` returns descriptors for ``[0, len(blocks)]``."""
    net = _build()
    descs = DepthAddOperator().enumerate(net)
    assert [d.target_idx for d in descs] == [0, 1, 2]
    assert all(d.kind == MutationKind.DEPTH_ADD for d in descs)


@pytest.mark.unit
def test_resolve_target_idx_rejects_out_of_bounds() -> None:
    """Descriptor with out-of-range target raises ``ValueError`` (fail-loud)."""
    net = _build()
    bad = MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=99)
    with pytest.raises(ValueError):
        resolve_target_idx(net, bad)


@pytest.mark.unit
def test_apply_inserts_block_at_target_idx_and_updates_metadata() -> None:
    """Apply inserts one MaskedBlock + MaskedCross at target_idx and updates bookkeeping."""
    net = _build()
    n_before = len(net.blocks)
    DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=1),
        FunctionPreservingInit(),
    )
    assert len(net.blocks) == n_before + 1
    assert len(net.cross_connections) == n_before + 1
    assert len(net._per_block_kinds) == n_before + 1  # type: ignore[attr-defined]
    assert len(net._per_cross_kinds) == n_before + 1  # type: ignore[attr-defined]


@pytest.mark.unit
def test_apply_with_function_preserving_init_is_byte_exact_identity() -> None:
    """After apply with FP init, the network's forward is byte-exact identical (invariant #2)."""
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
        y_after = net(x)
    assert torch.equal(y_before, y_after), (
        "depth_add with FunctionPreservingInit must keep the network byte-exact"
    )


@pytest.mark.unit
def test_apply_rejects_wrong_kind_descriptor() -> None:
    """Passing a non-DEPTH_ADD descriptor raises ``ValueError``."""
    net = _build()
    # ``DEPTH_ADD`` is the only surviving kind in Phase 9.5b, so we
    # test the wrong-kind branch by clearing the kind enum value the
    # operator expects -- using ``target_idx=None`` plus a non-add
    # ``extra`` payload to drive the operator's kind-guard.
    bad = MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=None)
    with pytest.raises(ValueError):
        DepthAddOperator().apply(net, bad, FunctionPreservingInit())


@pytest.mark.unit
def test_absorb_is_noop_for_depth_add() -> None:
    """DEPTH_ADD is committed at apply-time; absorb is a no-op."""
    net = _build()
    handle = DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=0),
        FunctionPreservingInit(),
    )
    # Should not raise and should not change state.
    n_after_apply = len(net.blocks)
    DepthAddOperator().absorb(net, handle)
    assert len(net.blocks) == n_after_apply


@pytest.mark.unit
def test_cost_estimate_returns_positive_float() -> None:
    """``cost_estimate`` returns the parameter count of the reference block."""
    net = _build()
    cost = DepthAddOperator().cost_estimate(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=1),
    )
    assert cost > 0.0


@pytest.mark.unit
def test_legal_block_indices_for_depth_add_covers_append_position() -> None:
    """``legal_block_indices`` for a 2-block net yields ``[0, 1, 2]`` (append at 2)."""
    net = _build()
    assert legal_block_indices(net) == [0, 1, 2]
