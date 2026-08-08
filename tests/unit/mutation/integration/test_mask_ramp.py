"""MaskRampIntegration tests (plan §3.4, §5.0 invariant #2).

Baseline integration strategy: ramps the new block's mask from 0.0 to
1.0 across the integration window. Convergence = closing_loss <=
baseline_loss * (1 + eps).

These tests use a scripted mock ``TrainLoop`` so the integration logic
is exercised in isolation without spinning up a real optimiser.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.descriptors import MutationHandle, MutationKind
from evolutionai.core.types.records import SegmentResult
from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration
from evolutionai.mutation.integration._state_transfer import ZeroWarmupTransfer


class _ScriptedTrainer(TrainLoop):
    """Returns a fixed ``SegmentResult`` per call.

    Implements the abstract ``TrainLoop.run_segment`` so the strategy
    can be exercised without touching a real optimiser (plan §3.4
    layer rule: integration binds to the ABC, never to a concrete
    trainer). Tracks how many segments were requested so tests can
    assert the strategy is driving, not rewriting.
    """

    def __init__(self, losses: list[float]) -> None:
        self._losses = list(losses)
        self.call_count = 0
        self.last_steps: int | None = None
        self.last_on_progress: Callable | None = None
        self.last_on_val: Callable | None = None
        self.last_stop_flag: Callable | None = None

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
        self.last_on_progress = on_progress
        self.last_on_val = on_val
        self.last_stop_flag = stop_flag
        idx = min(self.call_count - 1, len(self._losses) - 1)
        loss = self._losses[idx]
        return SegmentResult(
            closing_loss=loss,
            steps_used=steps,
            loss_curve=(loss,),
            extras={},
        )


class _FakeMaskedModule:
    """Stand-in for ``MaskedBlock`` exposing ``set_mask`` only."""

    def __init__(self) -> None:
        self.mask: float = -1.0  # sentinel: never set

    def set_mask(self, value: float) -> None:
        self.mask = float(value)


def _build_handle() -> tuple[MutationHandle, _FakeMaskedModule]:
    wrapped = _FakeMaskedModule()
    handle = MutationHandle(
        wrapped=wrapped,
        target_idx=0,
        op=MutationKind.DEPTH_ADD,
        transition_rewire=None,
        removes_slot=False,
        needs_optim_transfer=True,
    )
    return handle, wrapped


def test_constructor_rejects_negative_eps() -> None:
    """eps must be non-negative."""
    with pytest.raises(ValueError):
        MaskRampIntegration(ZeroWarmupTransfer(), eps=-0.1)


def test_constructor_rejects_non_positive_min_mask_step() -> None:
    """min_mask_step must be strictly positive."""
    with pytest.raises(ValueError):
        MaskRampIntegration(ZeroWarmupTransfer(), min_mask_step=0.0)
    with pytest.raises(ValueError):
        MaskRampIntegration(ZeroWarmupTransfer(), min_mask_step=-1e-3)


def test_integration_converges_when_loss_drops_below_threshold() -> None:
    """Convergence triggers as soon as closing_loss <= baseline_loss * (1 + eps)."""
    handle, wrapped = _build_handle()
    baseline_loss = 1.0
    trainer = _ScriptedTrainer(losses=[1.5, 1.2, 0.95, 0.9])
    strategy = MaskRampIntegration(ZeroWarmupTransfer(), eps=0.05)

    report = strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=None,
        trainer=trainer,
        baseline_loss=baseline_loss,
        max_steps=10,
    )

    assert report.converged is True
    assert report.steps_used == 3
    assert report.final_loss == 0.95
    assert wrapped.mask == pytest.approx(0.3, abs=1e-6)
    assert "loss" in report.reason.lower()


def test_integration_reports_exhausted_when_loss_never_drops() -> None:
    """If the trainer never reports loss <= baseline*(1+eps), report converged=False."""
    handle, wrapped = _build_handle()
    baseline_loss = 1.0
    trainer = _ScriptedTrainer(losses=[2.0, 1.9, 1.8, 1.7, 1.6])
    strategy = MaskRampIntegration(ZeroWarmupTransfer(), eps=0.01, min_mask_step=0.1)

    report = strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=None,
        trainer=trainer,
        baseline_loss=baseline_loss,
        max_steps=5,
    )

    assert report.converged is False
    assert report.steps_used == 5
    assert report.final_loss == 1.6
    assert wrapped.mask == pytest.approx(1.0, abs=1e-6)
    assert "exhausted" in report.reason.lower()


def test_integration_drives_trainer_one_step_at_a_time() -> None:
    """Strategy calls ``run_segment(steps=1)`` — does not rewrite the step loop."""
    handle, _ = _build_handle()
    # Loss always above threshold (so integration does not early-exit) and
    # stable enough to force the strategy through every step.
    trainer = _ScriptedTrainer(losses=[1.5] * 4)
    strategy = MaskRampIntegration(ZeroWarmupTransfer(), eps=0.01, min_mask_step=0.1)

    strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=None,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=4,
    )

    assert trainer.call_count == 4
    assert trainer.last_steps == 1, (
        "strategy must drive the trainer one step at a time, not rewrite it"
    )


def test_integration_raises_when_handle_lacks_set_mask() -> None:
    """Strategy rejects handles whose wrapped module has no set_mask."""

    class _BareModule:
        pass

    handle = MutationHandle(
        wrapped=_BareModule(),
        target_idx=0,
        op=MutationKind.DEPTH_ADD,
        transition_rewire=None,
        removes_slot=False,
        needs_optim_transfer=True,
    )
    trainer = _ScriptedTrainer(losses=[1.0])
    strategy = MaskRampIntegration(ZeroWarmupTransfer(), )

    with pytest.raises(TypeError):
        strategy.integrate(
            net=None,  # type: ignore[arg-type]
            handle=handle,
            optimizer=None,
            trainer=trainer,
            baseline_loss=1.0,
            max_steps=1,
        )


def test_integration_raises_on_non_positive_max_steps() -> None:
    """max_steps <= 0 is a programmer error — strategy refuses to run."""
    handle, _ = _build_handle()
    trainer = _ScriptedTrainer(losses=[1.0])
    strategy = MaskRampIntegration(ZeroWarmupTransfer(), )

    with pytest.raises(ValueError):
        strategy.integrate(
            net=None,  # type: ignore[arg-type]
            handle=handle,
            optimizer=None,
            trainer=trainer,
            baseline_loss=1.0,
            max_steps=0,
        )


def test_mask_increment_clamped_to_one_at_full_ramp() -> None:
    """Mask reaches exactly 1.0 (never overshoots) by the last step."""
    handle, wrapped = _build_handle()
    trainer = _ScriptedTrainer(losses=[2.0] * 10)
    strategy = MaskRampIntegration(ZeroWarmupTransfer(), eps=0.01, min_mask_step=0.1)

    report = strategy.integrate(
        net=None,  # type: ignore[arg-type]
        handle=handle,
        optimizer=None,
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=10,
    )

    assert report.converged is False
    assert wrapped.mask == pytest.approx(1.0, abs=1e-6)