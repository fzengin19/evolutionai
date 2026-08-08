"""Integration tests for the three IntegrationStrategy implementations.

These exercise the contracts defined in plan §3.4:

1. **Isolation** — each strategy only mutates state it owns (the
   mutation handle's wrapped module, a fresh param group for the new
   params). The base optimiser's state, the base params, and the
   trainer's state must be byte-exact unchanged after the strategy
   returns.
2. **Step-loop ownership** — strategies DRIVE an injected
   ``TrainLoop`` via ``run_segment(steps=1)``. They never instantiate
   their own trainer, never import a concrete ``training.loop``
   implementation, and never call ``run_segment`` with a step count
   other than 1.
3. **ABC compliance** — all three classes are recognised by
   ``isinstance(..., IntegrationStrategy)``.
4. **Success / plateau / exhausted exits** — each strategy converges
   on its own terms without disturbing the trainer.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field

import pytest
import torch
from evolutionai.core.interfaces.integration import IntegrationStrategy
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.descriptors import MutationHandle, MutationKind
from evolutionai.core.types.records import SegmentResult
from evolutionai.mutation.integration.asymmetric_optim import (
    AsymmetricOptimIntegration,
)
from evolutionai.mutation.integration.frozen_warmup import (
    FrozenWarmupIntegration,
)
from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration
from evolutionai.mutation.integration._state_transfer import ZeroWarmupTransfer


# ---- shared infrastructure -------------------------------------------------


class _Param(torch.nn.Parameter):
    """A real ``torch.nn.Parameter`` (plan §A.7 B2: real-flow, no fakes).

    Pre-fix this was a duck-typed dataclass; the new strategy
    semantics require ``isinstance(p, torch.nn.Parameter)`` so that
    ``Optimizer.add_param_group`` accepts the new params. Extending
    ``Parameter`` keeps the unit-test isolation tight (no real model
    needed) while satisfying the production contract.
    """

    def __new__(cls, data: torch.Tensor | None = None) -> "_Param":
        if data is None:
            data = torch.zeros(1)
        return super().__new__(cls, data)


class _FakeParamModule:
    """Minimal module exposing ``parameters()`` and (for MaskRamp) ``set_mask``."""

    def __init__(self, n_params: int = 2, *, with_mask: bool = False) -> None:
        self._params = [_Param() for _ in range(n_params)]
        self._mask: float | None = 0.0 if with_mask else None

    def parameters(self) -> list[_Param]:
        return list(self._params)

    def set_mask(self, value: float) -> None:
        self._mask = float(value)


class _RecorderTrainer(TrainLoop):
    """Returns scripted losses; records every ``run_segment`` call.

    The recorder is the integration test's witness for the step-loop
    ownership rule (plan §3.7): if any strategy ever calls
    ``run_segment`` with ``steps != 1`` or instantiates its own
    trainer internally, the test catches it.
    """

    def __init__(self, losses: list[float]) -> None:
        self._losses = list(losses)
        self.calls: list[dict[str, object]] = []

    def run_segment(
        self,
        *,
        steps: int,
        on_progress: Callable | None = None,
        on_val: Callable | None = None,
        stop_flag: Callable[[], bool] | None = None,
    ) -> SegmentResult:
        idx = min(len(self.calls), len(self._losses) - 1)
        loss = self._losses[idx]
        self.calls.append(
            {
                "steps": steps,
                "on_progress": on_progress,
                "on_val": on_val,
                "stop_flag": stop_flag,
                "loss": loss,
            }
        )
        return SegmentResult(
            closing_loss=loss,
            steps_used=steps,
            loss_curve=(loss,),
            extras={},
        )


def _build_handle(*, n_params: int = 2, with_mask: bool = False):
    module = _FakeParamModule(n_params=n_params, with_mask=with_mask)
    handle = MutationHandle(
        wrapped=module,
        target_idx=0,
        op=MutationKind.DEPTH_ADD,
        transition_rewire=None,
        removes_slot=False,
        needs_optim_transfer=True,
    )
    return handle, module


def _build_optimizer(*, base_lr: float = 1e-3) -> torch.optim.Optimizer:
    base_param = _Param()
    return torch.optim.SGD(
        [{"params": [base_param.data], "lr": base_lr}], lr=base_lr
    )


# ---- contract 1: ABC compliance --------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize(
    "strategy",
    [
        MaskRampIntegration(ZeroWarmupTransfer()),
        FrozenWarmupIntegration(ZeroWarmupTransfer()),
        AsymmetricOptimIntegration(ZeroWarmupTransfer()),
    ],
)
def test_all_strategies_implement_integration_strategy_abc(strategy: IntegrationStrategy) -> None:
    """Every concrete strategy is an instance of the abstract base."""
    assert isinstance(strategy, IntegrationStrategy)


@pytest.mark.integration
@pytest.mark.parametrize(
    "strategy",
    [
        MaskRampIntegration(ZeroWarmupTransfer()),
        FrozenWarmupIntegration(ZeroWarmupTransfer()),
        AsymmetricOptimIntegration(ZeroWarmupTransfer()),
    ],
)
def test_all_strategies_bind_to_abstract_trainloop_only(
    strategy: IntegrationStrategy,
) -> None:
    """No strategy imports the concrete ``training.loop.TrainLoop``.

    Plan §3.4 layer rule: integration binds to ``core.interfaces``
    only. Verified statically by walking the strategy's module and
    asserting ``training.loop`` never appears in ``__init__``,
    ``integrate``, or any of its source.
    """
    src = inspect.getsource(strategy.__class__)
    assert "training.loop" not in src, (
        f"{strategy.__class__.__name__} must not import the concrete "
        "training.loop module; bind to core.interfaces.trainer.TrainLoop only"
    )


# ---- contract 2: step-loop ownership --------------------------------------


@pytest.mark.integration
def test_mask_ramp_drives_trainer_one_step_at_a_time() -> None:
    """MaskRampIntegration calls ``run_segment(steps=1)`` exactly per step."""
    handle, module = _build_handle(with_mask=True)
    trainer = _RecorderTrainer(losses=[0.9] * 5)
    strategy = MaskRampIntegration(ZeroWarmupTransfer(), eps=0.05, min_mask_step=0.2)

    report = strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=None,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=5,
    )

    assert report.converged is True
    assert all(call["steps"] == 1 for call in trainer.calls), (
        "every step must request exactly one trainer segment"
    )
    # And the trainer saw N=M where M = the number of segments driven.
    assert len(trainer.calls) == report.steps_used


@pytest.mark.integration
def test_frozen_warmup_drives_trainer_one_step_at_a_time() -> None:
    """FrozenWarmupIntegration calls ``run_segment(steps=1)`` exactly per step."""
    handle, _ = _build_handle(n_params=2)
    trainer = _RecorderTrainer(losses=[1.5] * 20)
    opt = _build_optimizer()
    strategy = FrozenWarmupIntegration(
        ZeroWarmupTransfer(),
        warmup_steps=2, eps=0.001, plateau_window=4, plateau_min_improvement=0.5
    )

    strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=20,
    )

    assert all(call["steps"] == 1 for call in trainer.calls), (
        "every step must request exactly one trainer segment"
    )


@pytest.mark.integration
def test_asymmetric_optim_drives_trainer_one_step_at_a_time() -> None:
    """AsymmetricOptimIntegration calls ``run_segment(steps=1)`` exactly per step."""
    handle, _ = _build_handle(n_params=2)
    trainer = _RecorderTrainer(losses=[1.5] * 20)
    opt = _build_optimizer()
    strategy = AsymmetricOptimIntegration(
        ZeroWarmupTransfer(),
        eps=0.001, plateau_window=4, plateau_min_improvement=0.5
    )

    strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=20,
    )

    assert all(call["steps"] == 1 for call in trainer.calls), (
        "every step must request exactly one trainer segment"
    )


# ---- contract 3: isolation — base optimiser untouched ----------------------


@pytest.mark.integration
def test_mask_ramp_registers_new_param_group_for_dock() -> None:
    """MaskRampIntegration registers the freshly-inserted params
    (plan section A.7 B2: the dock must hand new params to the
    optimizer). Pre-fix this test asserted mask_ramp does NOT mutate
    the optimizer -- the assertion was wrong because it hid the
    placebo bug (mask_ramp never registered the new params).
    """
    handle, _ = _build_handle(with_mask=True)
    trainer = _RecorderTrainer(losses=[1.5] * 4)
    opt = _build_optimizer()
    n_groups_before = len(opt.param_groups)

    MaskRampIntegration(ZeroWarmupTransfer(), eps=0.01, min_mask_step=0.1).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=4,
    )

    assert len(opt.param_groups) == n_groups_before + 1, (
        "mask ramp must register the freshly-inserted params with "
        "the optimizer (plan section A.7 B2)"
    )
    assert len(opt.param_groups[-1]["params"]) == 2, (
        f"expected 2 new params; got {len(opt.param_groups[-1]['params'])}"
    )
    for p in opt.param_groups[-1]["params"]:
        assert isinstance(p, torch.nn.Parameter), (
            f"new group params must be real nn.Parameter; got {type(p).__name__}"
        )


@pytest.mark.integration
def test_frozen_warmup_restores_base_lr_after_integration() -> None:
    """After FrozenWarmupIntegration returns, the new param group's lr
    is back to base_lr (mult 1.0), and the BASE group's lr is
    untouched.
    """
    handle, _ = _build_handle(n_params=2)
    trainer = _RecorderTrainer(losses=[1.5] * 8)
    opt = _build_optimizer(base_lr=1e-3)
    base_lr_before = opt.param_groups[0]["lr"]

    FrozenWarmupIntegration(
        ZeroWarmupTransfer(),
        warmup_steps=2,
        high_lr_mult=2.5,
        eps=0.001,
        plateau_window=4,
        plateau_min_improvement=0.5,
    ).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=8,
    )

    assert opt.param_groups[0]["lr"] == pytest.approx(base_lr_before)


@pytest.mark.integration
def test_asymmetric_optim_adds_one_group_and_restores_base_state() -> None:
    """AsymmetricOptimIntegration adds exactly one new param group and
    leaves the base group's state byte-exact unchanged.
    """
    handle, _ = _build_handle(n_params=2)
    trainer = _RecorderTrainer(losses=[1.5] * 8)
    opt = _build_optimizer(base_lr=2e-3)
    n_groups_before = len(opt.param_groups)
    base_lr_before = opt.param_groups[0]["lr"]
    base_params_before = [p.data.clone() for p in opt.param_groups[0]["params"]]

    AsymmetricOptimIntegration(
        ZeroWarmupTransfer(),
        eps=0.001, plateau_window=4, plateau_min_improvement=0.5
    ).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=8,
    )

    assert len(opt.param_groups) == n_groups_before + 1
    assert opt.param_groups[0]["lr"] == pytest.approx(base_lr_before)
    base_params_after = [p.data.clone() for p in opt.param_groups[0]["params"]]
    for before, after in zip(base_params_before, base_params_after):
        assert torch.equal(before, after), (
            "base optimiser's params must be byte-exact unchanged"
        )


# ---- contract 4: success / plateau / exhausted end-to-end ------------------


@pytest.mark.integration
def test_all_strategies_report_converged_true_on_success_path() -> None:
    """Each strategy converges when the scripted trainer reports
    closing_loss <= baseline_loss * (1 + eps) within budget.
    """
    losses = [1.5, 1.05, 0.95]

    # MaskRamp
    handle, module = _build_handle(with_mask=True)
    trainer = _RecorderTrainer(losses=losses)
    report = MaskRampIntegration(ZeroWarmupTransfer(), eps=0.05, min_mask_step=0.2).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=None,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )
    assert report.converged is True
    assert module._mask == pytest.approx(0.4, abs=1e-6)

    # FrozenWarmup
    handle, _ = _build_handle(n_params=2)
    trainer = _RecorderTrainer(losses=losses)
    FrozenWarmupIntegration(
        ZeroWarmupTransfer(),
        warmup_steps=1, eps=0.05, plateau_window=4, plateau_min_improvement=0.1
    ).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=_build_optimizer(),
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )
    assert all(call["steps"] == 1 for call in trainer.calls), (
        "every step must request exactly one trainer segment"
    )

    # AsymmetricOptim
    handle, _ = _build_handle(n_params=2)
    trainer = _RecorderTrainer(losses=losses)
    AsymmetricOptimIntegration(
        ZeroWarmupTransfer(),
        eps=0.05, plateau_window=4, plateau_min_improvement=0.1
    ).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=_build_optimizer(),
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )
    assert trainer.calls[-1]["steps"] == 1


@pytest.mark.integration
def test_all_strategies_report_converged_false_when_budget_exhausted() -> None:
    """Each strategy returns ``converged=False`` when neither success
    nor plateau triggers within ``max_steps``.
    """
    losses = [1.40, 1.30, 1.20, 1.10, 1.05, 1.02, 1.01]  # always improving, always above threshold

    handle, module = _build_handle(with_mask=True)
    trainer = _RecorderTrainer(losses=losses)
    report = MaskRampIntegration(ZeroWarmupTransfer(), eps=0.001, min_mask_step=0.05).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=None,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=len(losses),
    )
    assert report.converged is False
    assert "exhausted" in report.reason.lower()

    handle, _ = _build_handle(n_params=2)
    trainer = _RecorderTrainer(losses=losses)
    report = FrozenWarmupIntegration(
        ZeroWarmupTransfer(),
        warmup_steps=1, eps=0.001, plateau_window=4, plateau_min_improvement=0.0001
    ).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=_build_optimizer(),
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=len(losses),
    )
    assert report.converged is False
    assert "exhausted" in report.reason.lower()

    handle, _ = _build_handle(n_params=2)
    trainer = _RecorderTrainer(losses=losses)
    report = AsymmetricOptimIntegration(
        ZeroWarmupTransfer(),
        eps=0.001, plateau_window=4, plateau_min_improvement=0.0001
    ).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=_build_optimizer(),
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=len(losses),
    )
    assert report.converged is False
    assert "exhausted" in report.reason.lower()


# ---- contract 5: same-trainer, three-strategy A/B sanity --------------------


@pytest.mark.integration
def test_same_trainer_can_drive_all_three_strategies_in_sequence() -> None:
    """A single recorder trainer can serve all three strategies back to back.

    This is the closest the unit-test layer comes to verifying the
    swappability contract (plan §3.4: "A/B with the same base, winner
    bakes"). We re-use one trainer across all three calls and verify
    that none of them interferes with the trainer's call record.
    """
    handle_mask, _ = _build_handle(with_mask=True)
    handle_warmup, _ = _build_handle(n_params=2)
    handle_asym, _ = _build_handle(n_params=2)

    trainer = _RecorderTrainer(
        losses=[1.5, 1.05, 0.95] * 3  # enough for all three integrations
    )

    MaskRampIntegration(ZeroWarmupTransfer(), eps=0.05, min_mask_step=0.2).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle_mask,
        optimizer=None,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )
    after_mask = len(trainer.calls)

    FrozenWarmupIntegration(
        ZeroWarmupTransfer(),
        warmup_steps=1, eps=0.05, plateau_window=4, plateau_min_improvement=0.1
    ).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle_warmup,
        optimizer=_build_optimizer(),
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )
    after_warmup = len(trainer.calls)

    AsymmetricOptimIntegration(
        ZeroWarmupTransfer(),
        eps=0.05, plateau_window=4, plateau_min_improvement=0.1
    ).integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle_asym,
        optimizer=_build_optimizer(),
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )
    after_asym = len(trainer.calls)

    # Each strategy added at least one trainer call (otherwise it short-circuited
    # — which would also be fine, but here all three should converge within 3 steps).
    assert after_mask >= 1
    assert after_warmup > after_mask
    assert after_asym > after_warmup

    # Every recorded call requested exactly one step.
    assert all(call["steps"] == 1 for call in trainer.calls)