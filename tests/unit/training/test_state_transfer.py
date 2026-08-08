from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
from evolutionai.core.interfaces.optimizer import OptimizerStateTransfer
from evolutionai.core.types.descriptors import MutationHandle, MutationKind, TransitionRewire
from evolutionai.training.optimizer.normuon import Normuon
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory


def test_optimizer_state_transfer_abc_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        OptimizerStateTransfer()


def test_optimizer_state_transfer_subclass_missing_transfer_cannot_instantiate() -> None:
    class _BrokenTransfer(OptimizerStateTransfer):
        pass

    with pytest.raises(TypeError):
        _BrokenTransfer()


def test_copy_momentum_transfer_is_optimizer_state_transfer_subclass(
    copy_momentum_transfer_cls,
) -> None:
    assert issubclass(copy_momentum_transfer_cls, OptimizerStateTransfer)


def test_zero_warmup_transfer_is_optimizer_state_transfer_subclass(
    zero_warmup_transfer_cls,
) -> None:
    assert issubclass(zero_warmup_transfer_cls, OptimizerStateTransfer)


def _populate_optimizer_state(optim: torch.optim.Optimizer, net: nn.Module) -> None:
    params = list(net.parameters())
    assert params, "net must have parameters to populate optimizer state"
    loss = sum((p.float() ** 2).sum() for p in params)
    optim.zero_grad()
    loss.backward()
    optim.step()
    for p in params:
        state = optim.state[p]
        assert "exp_avg" in state, "AdamW state must contain exp_avg after step"


def test_copy_momentum_transfer_clones_prev_block_state_for_depth_add(
    copy_momentum_transfer_cls, cold_network
) -> None:
    torch.manual_seed(0)
    net = cold_network
    assert len(net.blocks) >= 2, "fixture must have at least 2 blocks"

    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    _populate_optimizer_state(optim, net)

    append_idx = len(net.blocks)
    prev_block = net.blocks[append_idx - 1]
    source_block = net.blocks[1]
    new_block = copy.deepcopy(source_block)
    handle = MutationHandle(
        wrapped=new_block,
        target_idx=append_idx,
        op=MutationKind.DEPTH_ADD,
    )

    copy_momentum_transfer_cls().transfer(optim, net, handle)

    prev_params = [p for p in prev_block.parameters() if p.requires_grad]
    source_params = [p for p in source_block.parameters() if p.requires_grad]
    new_params = [p for p in new_block.parameters() if p.requires_grad]
    assert len(prev_params) == len(new_params) == len(source_params), (
        "deepcopy of an existing block must preserve parameter count"
    )

    for prev_p, source_p, new_p in zip(prev_params, source_params, new_params, strict=True):
        assert new_p in optim.state, (
            f"transfer must register state entry for new param id={id(new_p)}"
        )
        copied = optim.state[new_p].get("exp_avg")
        copied_sq = optim.state[new_p].get("exp_avg_sq")
        reference = optim.state[source_p].get("exp_avg")
        reference_sq = optim.state[source_p].get("exp_avg_sq")
        assert copied is not None and reference is not None, (
            "transfer must populate exp_avg for both old and new params"
        )
        assert copied_sq is not None and reference_sq is not None, (
            "transfer must populate exp_avg_sq for both old and new params"
        )
        assert copied.shape == reference.shape
        assert copied_sq.shape == reference_sq.shape
        assert torch.allclose(copied, reference, atol=1e-6), (
            "CopyMomentumTransfer must clone the previous block's exp_avg"
        )
        assert torch.allclose(copied_sq, reference_sq, atol=1e-6), (
            "CopyMomentumTransfer must clone the previous block's exp_avg_sq"
        )
        wrong_source = optim.state[prev_p].get("exp_avg")
        if wrong_source is not None and source_p is not prev_p:
            assert not torch.allclose(copied, wrong_source, atol=1e-6), (
                "transfer must copy from the block immediately before target_idx, "
                "not from net.blocks[0]"
            )


def test_zero_warmup_transfer_zeroes_new_block_state_for_depth_add(
    zero_warmup_transfer_cls, cold_network
) -> None:
    torch.manual_seed(0)
    net = cold_network
    assert len(net.blocks) >= 2

    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    _populate_optimizer_state(optim, net)

    new_block = copy.deepcopy(net.blocks[1])
    handle = MutationHandle(
        wrapped=new_block,
        target_idx=len(net.blocks),
        op=MutationKind.DEPTH_ADD,
    )

    zero_warmup_transfer_cls().transfer(optim, net, handle)

    new_params = [p for p in new_block.parameters() if p.requires_grad]
    for new_p in new_params:
        assert new_p in optim.state, (
            f"transfer must register state entry for new param id={id(new_p)}"
        )
        state = optim.state[new_p]
        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        assert exp_avg is not None and exp_avg_sq is not None, (
            "transfer must populate exp_avg and exp_avg_sq for new params"
        )
        assert torch.all(exp_avg == 0), "ZeroWarmupTransfer must zero exp_avg"
        assert torch.all(exp_avg_sq == 0), "ZeroWarmupTransfer must zero exp_avg_sq"


def test_copy_momentum_transfer_does_not_raise_on_simple_fixture(
    copy_momentum_transfer_cls, cold_network
) -> None:
    torch.manual_seed(0)
    net = cold_network
    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    _populate_optimizer_state(optim, net)

    new_block = copy.deepcopy(net.blocks[0])
    handle = MutationHandle(
        wrapped=new_block,
        target_idx=len(net.blocks),
        op=MutationKind.DEPTH_ADD,
    )

    copy_momentum_transfer_cls().transfer(optim, net, handle)


def test_zero_warmup_transfer_does_not_raise_on_simple_fixture(
    zero_warmup_transfer_cls, cold_network
) -> None:
    torch.manual_seed(0)
    net = cold_network
    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    _populate_optimizer_state(optim, net)

    new_block = copy.deepcopy(net.blocks[0])
    handle = MutationHandle(
        wrapped=new_block,
        target_idx=len(net.blocks),
        op=MutationKind.DEPTH_ADD,
    )

    zero_warmup_transfer_cls().transfer(optim, net, handle)


def test_copy_momentum_transfer_clones_normuon_momentum_buffer(
    copy_momentum_transfer_cls, cold_network
) -> None:
    """Regression for audit finding #21.

    NorMuon's optimizer state lives under the ``momentum_buffer`` key
    (see ``evolutionai/training/optimizer/normuon.py::_NormuonImpl.step``).
    Prior to the fix, ``CopyMomentumTransfer`` only copied ``exp_avg``
    + ``exp_avg_sq`` (AdamW keys) and silently no-op'd on NorMuon --
    a freshly inserted block started with a zero momentum buffer and
    lost the pre-trained momentum signal.
    """
    torch.manual_seed(0)
    net = cold_network
    assert len(net.blocks) >= 2, "fixture must have at least 2 blocks"

    optim = Normuon(net.parameters(), lr=1e-3)
    params = list(net.parameters())
    loss = sum((p.float() ** 2).sum() for p in params)
    optim.zero_grad()
    loss.backward()
    optim.step()
    for p in params:
        state = optim.state[p]
        assert "momentum_buffer" in state, (
            "NorMuon state must contain momentum_buffer after step"
        )

    append_idx = len(net.blocks)
    source_block = net.blocks[1]
    new_block = copy.deepcopy(source_block)
    handle = MutationHandle(
        wrapped=new_block,
        target_idx=append_idx,
        op=MutationKind.DEPTH_ADD,
    )

    copy_momentum_transfer_cls().transfer(optim, net, handle)

    source_params = [p for p in source_block.parameters() if p.requires_grad]
    new_params = [p for p in new_block.parameters() if p.requires_grad]
    assert len(source_params) == len(new_params)

    for source_p, new_p in zip(source_params, new_params, strict=True):
        assert new_p in optim.state, (
            f"transfer must register state entry for new param id={id(new_p)}"
        )
        copied = optim.state[new_p].get("momentum_buffer")
        reference = optim.state[source_p].get("momentum_buffer")
        assert copied is not None and reference is not None, (
            "transfer must populate momentum_buffer for the new block"
        )
        assert copied.shape == reference.shape
        assert torch.allclose(copied, reference, atol=1e-6), (
            "CopyMomentumTransfer must clone the previous block's "
            "momentum_buffer when the optimizer is NorMuon"
        )


def test_copy_momentum_transfer_sf_normuon_copies_m_not_iterates(
    copy_momentum_transfer_cls, cold_network
) -> None:
    """SFNorMuon (task 2): the transfer must copy the MOMENTUM ``m`` across a
    depth_add, but MUST NOT copy the schedule-free iterates ``x``/``y``/``z``.

    ``eval_point``/``train_point`` copy ``state["y"]``/``state["x"]`` straight into
    ``p.data``; seeding a freshly zero-inited (function-preserving) block's state
    with the previous block's iterates would overwrite its identity weights before a
    single step. So the transfer warm-starts momentum only.
    """
    torch.manual_seed(0)
    net = cold_network
    assert len(net.blocks) >= 2, "fixture must have at least 2 blocks"

    optim = SFNorMuonFactory().build(net, lr=1e-3, new_params={id(p) for p in net.parameters()})
    params = list(net.parameters())
    loss = sum((p.float() ** 2).sum() for p in params)
    optim.zero_grad()
    loss.backward()
    optim.step()
    for p in params:
        assert "m" in optim.state[p], "SFNorMuon state must contain m after step"

    append_idx = len(net.blocks)
    prev_block = net.blocks[append_idx - 1]     # transfer copies from target_idx - 1
    new_block = copy.deepcopy(prev_block)
    handle = MutationHandle(
        wrapped=new_block, target_idx=append_idx, op=MutationKind.DEPTH_ADD,
    )

    copy_momentum_transfer_cls().transfer(optim, net, handle)

    prev_params = [p for p in prev_block.parameters() if p.requires_grad]
    new_params = [p for p in new_block.parameters() if p.requires_grad]
    assert len(prev_params) == len(new_params)
    checked_m = False
    for prev_p, new_p in zip(prev_params, new_params, strict=True):
        state = optim.state.get(new_p, {})
        m_copied, m_ref = state.get("m"), optim.state[prev_p].get("m")
        if m_ref is not None and m_copied is not None:
            assert m_copied.shape == m_ref.shape
            assert torch.allclose(m_copied, m_ref, atol=1e-6), (
                "transfer must clone the previous block's SFNorMuon m"
            )
            checked_m = True
        # The schedule-free iterates must NEVER be transferred (would break the
        # new block's function-preserving zero-init on the next eval_point swap).
        for iterate_key in ("x", "y", "z"):
            assert iterate_key not in state, (
                f"transfer must NOT copy SFNorMuon iterate {iterate_key!r} "
                f"(function-preservation guard)"
            )
    assert checked_m, "expected at least one param-shaped m to be transferred"
