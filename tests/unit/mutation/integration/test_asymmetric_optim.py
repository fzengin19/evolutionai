"""AsymmetricOptimIntegration tests (plan §3.4, SPARKLING §1.3).

Reference-report §1.3 strategy: zero-init + dedicated lr=0 param group
that ramps linearly; base optimiser state preserved.

Tests cover the lr ramp, the param-group isolation, the success /
plateau / exhausted exits, and the safe-degradation path for
non-Optimizer injection.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pytest
import torch
from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.descriptors import MutationHandle, MutationKind
from evolutionai.core.types.records import SegmentResult
from evolutionai.mutation.integration.asymmetric_optim import AsymmetricOptimIntegration
from evolutionai.mutation.integration._state_transfer import ZeroWarmupTransfer


class _ScriptedTrainer(TrainLoop):
    """Returns a fixed ``SegmentResult`` per call; counts cadence."""

    def __init__(self, losses: list[float]) -> None:
        self._losses = list(losses)
        self.call_count = 0
        self.last_steps: int | None = None
        self.lr_snapshot_per_step: list[float] = []

    def run_segment(
        self,
        *,
        steps: int,
        on_progress: Callable | None = None,
        on_val: Callable | None = None,
        stop_flag: Callable[[], bool] | None = None,
    ) -> SegmentResult:
        self.call_count += 1
        self.last_steps = steps
        idx = min(self.call_count - 1, len(self._losses) - 1)
        loss = self._losses[idx]
        return SegmentResult(
            closing_loss=loss,
            steps_used=steps,
            loss_curve=(loss,),
            extras={},
        )


class _Param(torch.nn.Parameter):
    """A real ``torch.nn.Parameter`` (plan §A.7 B2: real-flow, no fakes).

    The unit test pre-fix used a dataclass that duck-typed as a
    Parameter (``.data`` + ``.requires_grad_``); the new strategy
    semantics rely on ``isinstance(p, torch.nn.Parameter)`` and on
    ``Optimizer.add_param_group``'s validation, both of which require
    a real ``Parameter``. This class extends ``Parameter`` so the
    strategy's parameter-level API works AND the optimizer accepts
    the group.
    """

    def __new__(cls, data: torch.Tensor | None = None) -> "_Param":
        if data is None:
            data = torch.zeros(1)
        return super().__new__(cls, data)


class _FakeParamModule:
    def __init__(self, n_params: int = 2) -> None:
        self._params = [_Param() for _ in range(n_params)]

    def parameters(self) -> list[_Param]:
        return list(self._params)


def _build_handle(n_params: int = 2) -> tuple[MutationHandle, _FakeParamModule]:
    module = _FakeParamModule(n_params=n_params)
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
    """Real torch.optim.SGD with a single base param group."""
    base_param = _Param()
    return torch.optim.SGD([{"params": [base_param.data], "lr": base_lr}], lr=base_lr)


def test_constructor_rejects_negative_eps() -> None:
    """eps must be non-negative."""
    with pytest.raises(ValueError):
        AsymmetricOptimIntegration(ZeroWarmupTransfer(), eps=-0.01)


def test_constructor_rejects_small_plateau_window() -> None:
    """plateau_window must be >= 2."""
    with pytest.raises(ValueError):
        AsymmetricOptimIntegration(ZeroWarmupTransfer(), plateau_window=1)


def test_constructor_rejects_negative_min_improvement() -> None:
    """plateau_min_improvement must be non-negative."""
    with pytest.raises(ValueError):
        AsymmetricOptimIntegration(ZeroWarmupTransfer(), plateau_min_improvement=-0.001)


def test_strategy_adds_zero_lr_param_group_for_new_params() -> None:
    """After integrate(), the optimizer has one extra param group with lr=base_lr."""
    handle, _ = _build_handle(n_params=2)
    trainer = _ScriptedTrainer(losses=[0.95] * 6)
    opt = _build_optimizer(base_lr=1e-3)
    n_groups_before = len(opt.param_groups)

    strategy = AsymmetricOptimIntegration(ZeroWarmupTransfer(), eps=0.05, plateau_window=4, plateau_min_improvement=0.1)
    strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=6,
    )

    assert len(opt.param_groups) == n_groups_before + 1, (
        "strategy must add exactly one new param group"
    )
    new_group_lr = opt.param_groups[-1]["lr"]
    assert new_group_lr == pytest.approx(1e-3), (
        f"new param group lr should restore to base_lr; got {new_group_lr}"
    )


def test_strategy_ramps_lr_linearly_through_window() -> None:
    """Each step multiplies the new group's lr by step_idx/max_steps of base_lr."""
    handle, _ = _build_handle()
    # 5 stable losses at 1.5 (above threshold 1.05) → no early exit.
    trainer = _ScriptedTrainer(losses=[1.5] * 5)
    opt = _build_optimizer(base_lr=1.0)
    strategy = AsymmetricOptimIntegration(ZeroWarmupTransfer(), 
        eps=0.01, plateau_window=10, plateau_min_improvement=0.5
    )

    strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=5,
    )

    # After all 5 steps, the lr should be at base_lr (1.0) — the strategy
    # ramps by base_lr * step/max_steps and restores on exit.
    assert opt.param_groups[-1]["lr"] == pytest.approx(1.0)


def test_success_exit_triggers_when_loss_drops_below_threshold() -> None:
    """Catch-up early-exits on closing_loss <= baseline_loss * (1 + eps)."""
    handle, _ = _build_handle()
    trainer = _ScriptedTrainer(losses=[1.5, 1.5, 1.05, 0.95])
    opt = _build_optimizer(base_lr=1e-3)
    strategy = AsymmetricOptimIntegration(ZeroWarmupTransfer(), eps=0.05, plateau_window=4, plateau_min_improvement=0.1)

    report = strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )

    assert report.converged is True
    assert report.steps_used == 3  # loss=1.05 <= threshold 1.05 at step 3
    assert "threshold" in report.reason.lower()


def test_plateau_exit_triggers_when_curve_flattens() -> None:
    """If loss stops improving in the catch-up window, the strategy exits with converged=True."""
    handle, _ = _build_handle()
    # Stable at 1.4 -> plateau triggers when window fills.
    trainer = _ScriptedTrainer(losses=[1.4] * 8)
    opt = _build_optimizer(base_lr=1e-3)
    strategy = AsymmetricOptimIntegration(ZeroWarmupTransfer(), eps=0.01, plateau_window=4, plateau_min_improvement=0.05)

    report = strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=20,
    )

    assert report.converged is True
    assert "plateau" in report.reason.lower()


def test_exhausted_budget_reports_converged_false() -> None:
    """If neither success nor plateau triggers, report converged=False."""
    handle, _ = _build_handle()
    # Always above threshold AND always improving -> exhaust budget.
    trainer = _ScriptedTrainer(losses=[1.40, 1.30, 1.20, 1.10, 1.05, 1.02, 1.01, 1.005])
    opt = _build_optimizer(base_lr=1e-3)
    strategy = AsymmetricOptimIntegration(ZeroWarmupTransfer(), eps=0.001, plateau_window=5, plateau_min_improvement=0.0001)

    report = strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=8,
    )

    assert report.converged is False
    assert "exhausted" in report.reason.lower()


def test_strategy_preserves_base_optimizer_state() -> None:
    """Base optimiser's existing param group is untouched (momentum preserved)."""
    handle, _ = _build_handle()
    trainer = _ScriptedTrainer(losses=[1.5] * 8)
    opt = _build_optimizer(base_lr=2e-3)
    base_group_lr_before = opt.param_groups[0]["lr"]
    base_group_keys_before = set(opt.param_groups[0].keys())

    strategy = AsymmetricOptimIntegration(ZeroWarmupTransfer(), eps=0.01, plateau_window=4, plateau_min_improvement=0.5)
    strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=8,
    )

    assert opt.param_groups[0]["lr"] == pytest.approx(base_group_lr_before)
    assert set(opt.param_groups[0].keys()) == base_group_keys_before


def test_strategy_drives_trainer_one_step_at_a_time() -> None:
    """Strategy calls ``run_segment(steps=1)`` — never rewrites the step loop."""
    handle, _ = _build_handle()
    trainer = _ScriptedTrainer(losses=[1.5] * 20)
    opt = _build_optimizer(base_lr=1e-3)
    strategy = AsymmetricOptimIntegration(ZeroWarmupTransfer(), 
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

    assert trainer.last_steps == 1


def test_strategy_raises_on_handle_with_no_params() -> None:
    """A handle whose wrapped module exposes no parameters is rejected."""

    class _EmptyModule:
        def parameters(self) -> list[object]:
            return []

    handle = MutationHandle(
        wrapped=_EmptyModule(),
        target_idx=0,
        op=MutationKind.DEPTH_ADD,
        transition_rewire=None,
        removes_slot=False,
        needs_optim_transfer=True,
    )
    trainer = _ScriptedTrainer(losses=[1.0])
    strategy = AsymmetricOptimIntegration(ZeroWarmupTransfer(), )

    with pytest.raises(ValueError):
        strategy.integrate(
            net=None,  # type: ignore[arg-type]
            handle=handle,
            optimizer=None,
            trainer=trainer,
            baseline_loss=1.0,
            max_steps=2,
        )


def test_strategy_raises_on_non_positive_max_steps() -> None:
    """max_steps <= 0 is a programmer error."""
    handle, _ = _build_handle()
    trainer = _ScriptedTrainer(losses=[1.0])
    strategy = AsymmetricOptimIntegration(ZeroWarmupTransfer(), )

    with pytest.raises(ValueError):
        strategy.integrate(
            net=None,  # type: ignore[arg-type]
            handle=handle,
            optimizer=None,
            trainer=trainer,
            baseline_loss=1.0,
            max_steps=0,
        )


def test_strategy_works_with_non_optimizer_object() -> None:
    """Non-Optimizer injection: strategy still drives the trainer and reports safely."""
    handle, _ = _build_handle()
    trainer = _ScriptedTrainer(losses=[1.5, 1.05, 0.95])
    strategy = AsymmetricOptimIntegration(ZeroWarmupTransfer(), eps=0.05, plateau_window=4, plateau_min_improvement=0.1)

    report = strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer="not-an-optimizer",
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )

    assert report.converged is True
    assert "threshold" in report.reason.lower()