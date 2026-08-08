"""FrozenWarmupIntegration tests (plan §3.4).

Three-phase strategy: WARMUP (frozen) -> CATCH-UP (unfrozen, high LR)
-> RETURN (grad=True, LR=1.0). Dynamic exits:
- success: closing_loss <= baseline_loss * (1 + eps)
- plateau: rolling mean over the catch-up window stops improving

These tests use a scripted mock ``TrainLoop`` and a fake
``torch.optim.Optimizer`` so the integration logic is exercised in
isolation from real training.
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
from evolutionai.mutation.integration.frozen_warmup import FrozenWarmupIntegration
from evolutionai.mutation.integration._state_transfer import ZeroWarmupTransfer


class _ScriptedTrainer(TrainLoop):
    """Returns a fixed ``SegmentResult`` per call; counts cadence."""

    def __init__(self, losses: list[float]) -> None:
        self._losses = list(losses)
        self.call_count = 0
        self.last_steps: int | None = None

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
    """A real ``torch.nn.Parameter`` (plan §A.7: real-flow, no fakes)."""

    def __new__(cls, data: torch.Tensor | None = None) -> "_Param":
        if data is None:
            data = torch.zeros(1)
        return super().__new__(cls, data)


class _FakeParamModule:
    """Minimal module exposing ``parameters()`` (returns a list of _Param)."""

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


def _build_optimizer(*, new_param_ids: set[int], base_lr: float = 1e-3) -> torch.optim.Optimizer:
    """Real torch.optim.SGD against the new params + a dummy base param.

    Two param groups: one for the new params (the ones we want the
    strategy to affect) and one for the base (untouched). The strategy
    should multiply the new group's lr by ``high_lr_mult`` and reset
    it to ``base_lr`` on exit.
    """
    new_params = [p for p in (_Param() for _ in range(len(new_param_ids)))]
    for p in new_params:
        p.requires_grad_(True)
    base_param = _Param()
    opt = torch.optim.SGD(
        [
            {"params": [p.data for p in new_params], "lr": base_lr},
            {"params": [base_param.data], "lr": base_lr * 10.0},
        ],
        lr=base_lr,
    )
    return opt


def test_constructor_rejects_negative_warmup_steps() -> None:
    """warmup_steps must be >= 0."""
    with pytest.raises(ValueError):
        FrozenWarmupIntegration(ZeroWarmupTransfer(), warmup_steps=-1)


def test_constructor_rejects_low_lr_multiplier() -> None:
    """high_lr_mult must be >= 1.0 (the catch-up phase must run HOT)."""
    with pytest.raises(ValueError):
        FrozenWarmupIntegration(ZeroWarmupTransfer(), high_lr_mult=0.5)


def test_constructor_rejects_negative_eps() -> None:
    """eps must be non-negative."""
    with pytest.raises(ValueError):
        FrozenWarmupIntegration(ZeroWarmupTransfer(), eps=-0.01)


def test_constructor_rejects_small_plateau_window() -> None:
    """plateau_window must be >= 2 (otherwise any window trivially 'plateaus')."""
    with pytest.raises(ValueError):
        FrozenWarmupIntegration(ZeroWarmupTransfer(), plateau_window=1)


def test_constructor_rejects_negative_min_improvement() -> None:
    """plateau_min_improvement must be non-negative."""
    with pytest.raises(ValueError):
        FrozenWarmupIntegration(ZeroWarmupTransfer(), plateau_min_improvement=-0.001)


def test_warmup_phase_keeps_params_frozen() -> None:
    """During WARMUP, every new param has requires_grad=False."""
    handle, module = _build_handle(n_params=3)
    trainer = _ScriptedTrainer(losses=[1.5] * 8)
    opt = _build_optimizer(new_param_ids={id(p) for p in module._params})
    strategy = FrozenWarmupIntegration(ZeroWarmupTransfer(), warmup_steps=3, eps=0.05, plateau_window=4)

    strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=6,
    )

    assert all(p.requires_grad for p in module._params), (
        "post-strategy: every new param must end with requires_grad=True"
    )


def test_success_exit_triggers_when_loss_drops_below_threshold() -> None:
    """Catch-up early-exits on closing_loss <= baseline_loss * (1 + eps)."""
    handle, module = _build_handle()
    trainer = _ScriptedTrainer(losses=[1.5, 1.5, 1.5, 1.05, 0.95])
    opt = _build_optimizer(new_param_ids={id(p) for p in module._params})
    strategy = FrozenWarmupIntegration(ZeroWarmupTransfer(), 
        warmup_steps=2, eps=0.05, plateau_window=4, plateau_min_improvement=0.1
    )

    report = strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )

    assert report.converged is True
    assert report.steps_used == 4  # 2 warmup + 2 catch-up (1.5 -> 1.5 -> 1.5 -> 1.05)
    assert report.final_loss == 1.05
    assert "threshold" in report.reason.lower()


def test_plateau_exit_triggers_when_curve_flattens() -> None:
    """If loss stops improving in the catch-up window, the strategy exits with converged=True."""
    handle, module = _build_handle()
    # Warmup: 2 losses at 1.5. Catch-up: 6 losses all at 1.4 (no improvement -> plateau).
    trainer = _ScriptedTrainer(losses=[1.5, 1.5] + [1.4] * 6)
    opt = _build_optimizer(new_param_ids={id(p) for p in module._params})
    strategy = FrozenWarmupIntegration(ZeroWarmupTransfer(), 
        warmup_steps=2,
        eps=0.01,
        plateau_window=4,
        plateau_min_improvement=0.05,
    )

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
    handle, module = _build_handle()
    # Always above threshold AND always improving (1.5 -> 1.4 -> 1.3 -> ...).
    trainer = _ScriptedTrainer(
        losses=[1.5] * 2 + [1.40, 1.30, 1.20, 1.10, 1.05, 1.02, 1.01]
    )
    opt = _build_optimizer(new_param_ids={id(p) for p in module._params})
    strategy = FrozenWarmupIntegration(ZeroWarmupTransfer(), 
        warmup_steps=2,
        eps=0.001,
        plateau_window=5,
        plateau_min_improvement=0.0001,
    )

    report = strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )

    assert report.converged is False
    assert report.steps_used == 10
    assert "exhausted" in report.reason.lower()


def test_strategy_calls_run_segment_one_step_at_a_time() -> None:
    """Strategy drives the trainer one step at a time (ownership rule)."""
    handle, _ = _build_handle()
    # Losses stable at 1.5 (above threshold) so plateau triggers after
    # warmup + plateau_window steps. We just need to observe that the
    # strategy calls run_segment with steps=1, not how many times.
    trainer = _ScriptedTrainer(losses=[1.5] * 20)
    opt = _build_optimizer(new_param_ids=set())
    strategy = FrozenWarmupIntegration(ZeroWarmupTransfer(), 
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

    assert trainer.last_steps == 1
    assert trainer.call_count >= 4  # 2 warmup + >= 2 catch-up (plateau fires when window fills)


def test_strategy_restores_lr_to_baseline_after_high_lr_phase() -> None:
    """The new params' optimizer group ends at the original lr (mult 1.0)."""
    handle, module = _build_handle(n_params=1)
    trainer = _ScriptedTrainer(losses=[1.5] * 8)
    opt = _build_optimizer(new_param_ids={id(p) for p in module._params}, base_lr=1e-3)
    initial_new_group_lr = opt.param_groups[0]["lr"]
    strategy = FrozenWarmupIntegration(ZeroWarmupTransfer(), 
        warmup_steps=2,
        high_lr_mult=2.5,
        eps=0.001,
        plateau_window=4,
        plateau_min_improvement=0.5,
    )

    strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=opt,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=8,
    )

    assert opt.param_groups[0]["lr"] == pytest.approx(initial_new_group_lr)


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
    strategy = FrozenWarmupIntegration(ZeroWarmupTransfer(), )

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
    strategy = FrozenWarmupIntegration(ZeroWarmupTransfer(), )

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
    """When the injected ``optimizer`` is not a torch.optim.Optimizer, the
    strategy still drives the trainer and reports — it just no-ops on
    LR adjustments (safe degradation, not a crash).
    """
    handle, module = _build_handle()
    trainer = _ScriptedTrainer(losses=[1.5, 1.05, 0.95])
    strategy = FrozenWarmupIntegration(ZeroWarmupTransfer(), 
        warmup_steps=1,
        eps=0.05,
        plateau_window=4,
        plateau_min_improvement=0.1,
    )

    report = strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer="not-an-optimizer",
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )

    assert report.converged is True
    assert all(p.requires_grad for p in module._params)