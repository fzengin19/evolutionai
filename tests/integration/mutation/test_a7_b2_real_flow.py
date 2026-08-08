"""B2 real-flow regression test (plan section A.7 B2).

Pre-fix the three integration strategies (mask_ramp, frozen_warmup,
asymmetric_optim) silently DROPPED the freshly-inserted block's
parameters from the live optimizer:

- ``mask_ramp`` and ``frozen_warmup`` never called
  ``optimizer.add_param_group`` for the new params.
- ``asymmetric_optim`` called ``optimizer.param_groups.append`` (not
  ``add_param_group``) with ``[p.data for p in new_params]`` -- the
  Tensor views, not the ``nn.Parameter`` instances.

End result: ``TrainLoop._step`` iterates only ``optimizer.param_groups``
(line 121 of ``training/loop.py``), so ``optimizer.step()`` never
updates the new block. The new block is left at its
``init.init()`` values forever.

The pre-fix unit tests hid this because they:
1. Used a fake ``_Param`` dataclass (not a real ``nn.Parameter``).
2. Used a scripted trainer that NEVER called ``optimizer.step()``.

This test drives the real flow end-to-end:
- Build a real ``torch.optim.Adam`` over the pre-dock ``MindNetwork``.
- Apply ``DepthAddOperator`` (which inserts a new ``MaskedBlock``).
- Run ``MaskRampIntegration.integrate(...)`` against an instrumented
  trainer that ACTUALLY calls ``optimizer.step()``.
- Assert: every new block parameter has changed after integration.

Pre-fix: assertion fails (the new block's params stay at init values).
Post-fix: assertion passes.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.descriptors import MutationDescriptor, MutationKind
from evolutionai.core.types.records import SegmentResult
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry
from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration
from evolutionai.mutation.integration._state_transfer import ZeroWarmupTransfer
from evolutionai.mutation.operators.depth_add import DepthAddOperator
from evolutionai.mutation.init.function_preserving import FunctionPreservingInit

_DIM = 16
_BATCH = 2
_SEQ = 8
_VOCAB = 64
_N_BLOCKS = 2


class _RealStepTrainer(TrainLoop):
    """Trainer that performs a real forward+backward+step per segment.

    Unlike the pre-fix ``_ScriptedTrainer`` / ``_RecorderTrainer``
    fakes, this trainer actually drives the optimizer: it runs a
    forward on random tokens, computes a loss against random targets,
    calls ``loss.backward()`` and ``optimizer.step()``. The only fake
    here is the input/target -- the gradient flow is real, so any
    parameter that is registered in ``optimizer.param_groups`` will
    be updated; any parameter that is NOT registered will not.
    """

    def __init__(self, optimizer: torch.optim.Optimizer) -> None:
        self._optimizer = optimizer

    def run_segment(
        self,
        *,
        steps: int,
        on_progress: Callable | None = None,
        on_val: Callable | None = None,
        stop_flag: Callable[[], bool] | None = None,
    ) -> SegmentResult:
        net = getattr(self._optimizer, "_net_for_step", None)
        if net is None:
            raise RuntimeError(
                "_RealStepTrainer requires the network to be attached "
                "via optimizer._net_for_step before run_segment"
            )
        losses: list[float] = []
        for _ in range(steps):
            tokens = torch.randint(0, _VOCAB, (_BATCH, _SEQ))
            logits = net(tokens)
            loss = logits.float().mean()
            loss.backward()
            self._optimizer.step()
            self._optimizer.zero_grad()
            losses.append(float(loss.item()))
        return SegmentResult(
            closing_loss=losses[-1],
            steps_used=steps,
            loss_curve=tuple(losses),
            extras={},
        )


def _build_small_network() -> MindNetwork:
    torch.manual_seed(0)
    return MindNetwork(
        dim=_DIM, vocab_size=_VOCAB, max_seq_len=_SEQ,
        n_heads=2, head_dim=8, n_blocks=_N_BLOCKS,
        position_kind="rope", attention_kind="softmax",
        ffn_kind="swiglu", norm_kind="pre_rms",
        cross_kind="none", registry=AxisRegistry.default(),
    )


@pytest.mark.integration
def test_real_flow_new_block_params_change_after_optim_step() -> None:
    """B2: dock + integrate + real optim.step() must update the new block.

    The PRODUCTION init path is ``SymmetryBreakInit`` -- it composes
    ``FunctionPreservingInit`` (zeros every Linear so the residual
    contribution is zero at apply-time, preserving plan section
    5.0 invariant #2) with a small Gaussian perturbation on the
    input-side projections only (so every new param has a non-zero
    gradient once the mask ramp starts).

    Build a real SGD over the pre-dock net (so the optimizer is
    constructed BEFORE the dock -- this is the real flow). Apply a
    real ``DepthAddOperator`` with ``SymmetryBreakInit`` (the
    production init). Run ``MaskRampIntegration.integrate`` with a
    real trainer that calls ``optimizer.step()`` per segment. After
    the ramp, every new param must have changed from its init value.

    Pre-fix: ``FunctionPreservingInit`` alone zeros every Linear
    weight, so ``d loss / d Linear == 0`` and ``optimizer.step()``
    updates nothing -- the new block is stuck at its init values
    forever (the B2 placebo bug). Post-fix: ``SymmetryBreakInit``
    breaks the gradient symmetry on the input-side projections, so
    every new param has a non-zero gradient and ``optimizer.step()``
    mutates them -- the assertion passes.
    """
    from evolutionai.mutation.init.symmetry_break import SymmetryBreakInit

    net = _build_small_network()
    # SGD with momentum=0 so the FIRST step is non-zero: ``param -= lr * grad``.
    # Adam's bias-correction makes the first step a literal no-op
    # (``m_hat = m / (1 - beta1^1) = 0``), which masks the B2 fix.
    optim = torch.optim.SGD(net.parameters(), lr=1.0, momentum=0.0)
    optim._net_for_step = net  # type: ignore[attr-defined]

    # Snapshot the network's forward BEFORE the dock so we can later
    # assert the function-preserving invariant #2 (plan section 5.0):
    # the new block contributes zero residual at apply-time, so
    # ``net(x)`` is byte-exact identical pre- and post-dock while
    # the mask is still at 0. SymmetryBreakInit preserves this by
    # keeping the output projections (attention.out, ffn.w3) at
    # exactly zero -- only the input-side projections are perturbed.
    x_probe = torch.randint(0, _VOCAB, (_BATCH, _SEQ))
    net.eval()
    with torch.no_grad():
        pre_dock_logits = net(x_probe)
    net.train()

    new_block_handle = DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=1),
        SymmetryBreakInit(),
    )
    new_block = new_block_handle.wrapped

    # ASSERT 2 (B2): function-preserving invariant #2 must hold at
    # apply-time. The new block's mask starts at 0 (MaskedBlock
    # default), so the forward routes through the IdentityBlock base
    # -- ``net(x)`` is byte-exact identical to the pre-dock snapshot.
    assert new_block_handle.wrapped._mask_val == 0.0, (
        "MaskedBlock must start with mask=0 so the function-preserving "
        "contract holds at apply-time (plan section 5.0 invariant #2)"
    )
    net.eval()
    with torch.no_grad():
        post_dock_logits = net(x_probe)
    net.train()
    assert torch.equal(pre_dock_logits, post_dock_logits), (
        "net(x) is NOT byte-exact identical pre-dock vs post-dock; "
        "the function-preserving invariant #2 (plan section 5.0) is "
        "broken by SymmetryBreakInit -- the perturbation must not "
        "leak into the residual stream at apply-time (mask=0)"
    )

    new_params = list(new_block.parameters())
    init_snapshot = [p.detach().clone() for p in new_params]

    trainer = _RealStepTrainer(optim)
    MaskRampIntegration(state_transfer=ZeroWarmupTransfer(), eps=0.01, min_mask_step=0.1).integrate(
        net=net,
        handle=new_block_handle,
        optimizer=optim,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=3,
    )

    # Force mask=1.0 again (the integration may have left it below 1)
    # and run one more forward+backward+step so the NEW branch's
    # parameters are guaranteed to receive a gradient.
    new_block.set_mask(1.0)
    trainer.run_segment(steps=3)

    changed = 0
    for p, before in zip(new_params, init_snapshot):
        if not torch.equal(p.detach(), before):
            changed += 1

    # ASSERT 1 (B2): every new param must have changed. Pre-fix
    # (FunctionPreservingInit alone) the new block had zero gradients
    # on every Linear, so optimizer.step() updated nothing and this
    # assertion failed with changed == 0. Post-fix
    # (SymmetryBreakInit) the input-side projections are perturbed,
    # gradients flow, and every param updates.
    assert changed == len(new_params), (
        f"Only {changed}/{len(new_params)} of the new block's "
        "parameters changed after the integration. With "
        "SymmetryBreakInit (production init path) every new param "
        "must receive a non-zero gradient and be updated by "
        "optimizer.step() -- if some params are stuck at their init "
        "values, the B2 placebo bug has regressed: either the "
        "perturbation is missing, the output projections were "
        "perturbed (zero-residual broken), or the new params are "
        "not registered with the optimizer (register_new_params)."
    )


@pytest.mark.integration
def test_real_flow_new_params_appear_in_optimizer_after_integrate() -> None:
    """B2: after integrate, the optimizer knows about the new params.

    Build a real Adam over the pre-dock net. Apply depth_add. Run
    MaskRampIntegration. Assert the optimizer now has one more param
    group than before, AND that the new group's params are exactly
    the new block's ``nn.Parameter`` instances (not Tensor views --
    plan section A.7 B2).
    """
    net = _build_small_network()
    optim = torch.optim.SGD(net.parameters(), lr=1.0, momentum=0.0)
    optim._net_for_step = net  # type: ignore[attr-defined]
    n_groups_before = len(optim.param_groups)
    n_params_before = sum(
        len(g["params"]) for g in optim.param_groups
    )

    new_block_handle = DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=0),
        FunctionPreservingInit(),
    )
    new_params = list(new_block_handle.wrapped.parameters())
    n_new_params = len(new_params)

    trainer = _RealStepTrainer(optim)
    MaskRampIntegration(state_transfer=ZeroWarmupTransfer(), eps=0.01, min_mask_step=0.1).integrate(
        net=net,
        handle=new_block_handle,
        optimizer=optim,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=2,
    )

    # register_new_params preserves the SF-NorMuon 2D/1D grouping contract, so a block
    # that has BOTH matrices and 1-D params (norms/biases) adds one group per non-empty
    # ndim class (up to +2): the 1-D params land in their own weight_decay=0 group.
    has_2d = any(p.ndim >= 2 for p in new_params)
    has_1d = any(p.ndim < 2 for p in new_params)
    expected_new_groups = int(has_2d) + int(has_1d)
    assert len(optim.param_groups) == n_groups_before + expected_new_groups, (
        f"optimizer grew by {len(optim.param_groups) - n_groups_before} "
        f"groups; expected +{expected_new_groups} (one per 2D/1D class, A.7 B2)"
    )
    new_groups = optim.param_groups[n_groups_before:]
    assert sum(len(g["params"]) for g in new_groups) == n_new_params, (
        "the new groups together must hold exactly the new block's params"
    )
    assert n_params_before + n_new_params == sum(
        len(g["params"]) for g in optim.param_groups
    ), "total param count must be (base + new)"

    # Every 1-D param must sit in a weight_decay=0 group (no decay pulling it to zero).
    for g in new_groups:
        if all(p.ndim < 2 for p in g["params"]):
            assert g["weight_decay"] == 0.0, "1-D new params must have weight_decay=0"
    for g in new_groups:
        for p in g["params"]:
            assert isinstance(p, torch.nn.Parameter), (
                f"new group params must be real nn.Parameter; got {type(p).__name__}"
            )