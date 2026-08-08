"""B3 regression test (plan section A.7 B3).

Pre-fix, ``OptimizerStateTransfer.transfer()`` was defined + 3 concrete
implementations but **0 production call sites**. The freshly-inserted
block's parameters ended up with no Adam moment state. Post-fix: every
integration strategy calls ``self._state_transfer.transfer(optimizer,
net, handle)`` after ``register_new_params`` to seed the new params'
optimizer state. This test drives a real ``MaskRampIntegration`` with
the default ``ZeroWarmupTransfer`` end-to-end and asserts that every
new param has a non-empty, finite optimizer-state entry.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.core.interfaces.optimizer import OptimizerStateTransfer
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.descriptors import MutationDescriptor, MutationKind
from evolutionai.core.types.records import SegmentResult
from evolutionai.mutation.integration._state_transfer import ZeroWarmupTransfer
from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration
from evolutionai.mutation.init.function_preserving import FunctionPreservingInit
from evolutionai.mutation.operators.depth_add import DepthAddOperator

_DIM = 16
_VOCAB = 64
_N_BLOCKS = 2


def _build_network() -> torch.nn.Module:
    from evolutionai.model.network import MindNetwork
    from evolutionai.model.registry import AxisRegistry
    torch.manual_seed(0)
    return MindNetwork(
        dim=_DIM, vocab_size=_VOCAB, max_seq_len=8,
        n_heads=2, head_dim=8, n_blocks=_N_BLOCKS,
        position_kind="rope", attention_kind="softmax",
        ffn_kind="swiglu", norm_kind="pre_rms",
        cross_kind="none", registry=AxisRegistry.default(),
    )


class _NoopTrainer(TrainLoop):
    """Trainer stub that returns a fixed SegmentResult.

    The strategy only needs the integrate() side effect on
    ``optim.state``; the trainer is not exercised.
    """

    def run_segment(
        self, *, steps, on_progress=None, on_val=None, stop_flag=None
    ) -> SegmentResult:
        return SegmentResult(
            closing_loss=1.0, steps_used=steps,
            loss_curve=(1.0,), extras={},
        )


@pytest.mark.integration
def test_b3_zero_warmup_transfer_seeds_optimizer_state_for_new_params() -> None:
    """After integrate, every new param has a non-empty optimizer state.

    Pre-fix: ``ZeroWarmupTransfer.transfer`` was never called, so the
    fresh block's params had no ``exp_avg`` / ``exp_avg_sq`` / ``step``
    in ``optim.state``. Post-fix: ``state_transfer.transfer`` runs as
    part of ``integrate()`` and seeds fresh zeros for each new param.
    """
    net = _build_network()
    optim = torch.optim.SGD(net.parameters(), lr=1e-3)
    handle = DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=1),
        FunctionPreservingInit(),
    )
    new_params = list(handle.wrapped.parameters())

    transfer = ZeroWarmupTransfer()
    MaskRampIntegration(
        eps=0.5, min_mask_step=0.5, state_transfer=transfer,
    ).integrate(
        net=net, handle=handle, optimizer=optim,
        trainer=_NoopTrainer(), baseline_loss=1.0, max_steps=2,
    )

    missing = [p for p in new_params if p not in optim.state]
    assert not missing, (
        f"transfer() was not called for {len(missing)}/{len(new_params)} "
        f"new params -- plan section A.7 B3 regression"
    )
    for p in new_params:
        state = optim.state[p]
        for key in ("exp_avg", "exp_avg_sq", "step"):
            assert key in state, f"missing {key} in optim.state[{p}]"
            assert state[key] is not None
            value = state[key]
            if not isinstance(value, torch.Tensor):
                value = torch.tensor(value)
            assert torch.isfinite(value.to(torch.float32)).all(), (
                f"non-finite {key} in optim.state[{p}]: {state[key]}"
            )


@pytest.mark.integration
def test_b3_transfer_injection_is_abstract_only() -> None:
    """``OptimizerStateTransfer.transfer`` is the only required seam.

    The integration strategy is decoupled from the concrete transfer
    impl. A user-defined custom transfer can be injected without
    touching the strategy.
    """
    class _MyCustomTransfer(OptimizerStateTransfer):
        def __init__(self) -> None:
            self.called = 0

        def transfer(self, optim, net, handle):
            self.called += 1

    custom = _MyCustomTransfer()
    net = _build_network()
    optim = torch.optim.SGD(net.parameters(), lr=1e-3)
    handle = DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=0),
        FunctionPreservingInit(),
    )
    MaskRampIntegration(
        eps=0.1, min_mask_step=0.5, state_transfer=custom,
    ).integrate(
        net=net, handle=handle, optimizer=optim,
        trainer=_NoopTrainer(), baseline_loss=1.0, max_steps=1,
    )
    assert custom.called == 1, (
        f"custom transfer was called {custom.called} times; expected 1"
    )


@pytest.mark.integration
def test_b3_state_transfer_none_does_not_crash_default_construction() -> None:
    """B3 None-guard: ``MaskRampIntegration()`` (default ``state_transfer=None``)
    must not raise ``AttributeError`` on ``self._state_transfer.transfer``.

    Pre-fix: the constructor default of ``state_transfer`` was
    ``None`` and the integrate() body called
    ``self._state_transfer.transfer(...)`` unconditionally -- so a
    default-constructed strategy crashed the moment integrate() was
    invoked. Post-fix: integrate() guards ``None`` and skips the
    transfer call. The trainer still drives the run; only the
    state-seed step is skipped.
    """
    from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration

    net = _build_network()
    optim = torch.optim.SGD(net.parameters(), lr=1e-3)
    handle = DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=0),
        FunctionPreservingInit(),
    )
    # Default-construct: state_transfer defaults to None.
    strategy = MaskRampIntegration(eps=0.5, min_mask_step=0.5)
    # The regression: integrate() must not raise AttributeError on the
    # None transfer. The trainer is a no-op so we only assert the call
    # path completes.
    strategy.integrate(
        net=net,
        handle=handle,
        optimizer=optim,
        trainer=_NoopTrainer(),
        baseline_loss=1.0,
        max_steps=2,
    )
    # And the strategy's own state_transfer attribute is still None
    # (the guard only skips the call -- it does not silently inject a
    # default transfer).
    assert strategy._state_transfer is None, (
        "the None-guard must skip the call, not silently install a "
        "default transfer (B3 regression for the explicit opt-out)"
    )
