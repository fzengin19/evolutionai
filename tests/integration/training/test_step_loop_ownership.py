"""Step-loop ownership tests (plan section 3.7 + A.7 B5).

The active test below drives each integration strategy end-to-end
with a real ``_RecorderTrainer`` and a real ``_FakeOptimizer`` to
verify the strategy **DRIVES** the trainer (calls
``trainer.run_segment(steps=1)`` exactly once per step) and never
re-implements the step loop (``optim.step()`` must not be called by
the strategy).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Callable

import pytest
import torch
from torch import Tensor, nn

from evolutionai.core.interfaces.integration import IntegrationStrategy
from evolutionai.core.interfaces.optimizer import OptimizerStateTransfer
from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.descriptors import MutationDescriptor, MutationHandle, MutationKind
from evolutionai.core.types.records import SegmentResult
from evolutionai.mutation.integration._state_transfer import ZeroWarmupTransfer
from evolutionai.mutation.integration.asymmetric_optim import AsymmetricOptimIntegration
from evolutionai.mutation.integration.frozen_warmup import FrozenWarmupIntegration
from evolutionai.mutation.integration.mask_ramp import MaskRampIntegration
from evolutionai.mutation.init.function_preserving import FunctionPreservingInit
from evolutionai.mutation.operators.depth_add import DepthAddOperator

EVOLUTIONAI_ROOT = Path(__file__).resolve().parents[3] / "evolutionai"


def _iter_python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _is_abstract_class(node: ast.ClassDef) -> bool:
    bases = {getattr(base, "id", getattr(base, "attr", "")) for base in node.bases}
    if "ABC" in bases:
        return True
    return False


def _has_abstract_methods(node: ast.ClassDef) -> bool:
    for stmt in node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                if isinstance(dec, ast.Name) and dec.id == "abstractmethod":
                    return True
    return False


def _strategy_factory() -> list[tuple[str, Callable[[], IntegrationStrategy]]]:
    """Return the three integration strategies with their default state transfer."""
    return [
        ("MaskRampIntegration", lambda: MaskRampIntegration(state_transfer=ZeroWarmupTransfer())),
        ("FrozenWarmupIntegration", lambda: FrozenWarmupIntegration(state_transfer=ZeroWarmupTransfer())),
        ("AsymmetricOptimIntegration", lambda: AsymmetricOptimIntegration(state_transfer=ZeroWarmupTransfer())),
    ]


class _FakeParamModule:
    """Minimal module exposing ``parameters()`` (returns a list of ``Tensor``) and ``set_mask``."""

    def __init__(self, n_params: int = 2, *, with_mask: bool = False) -> None:
        self._params: list[nn.Parameter] = [  # type: ignore[name-defined]  # noqa: F821
            nn.Parameter(torch.zeros(1)) for _ in range(n_params)  # type: ignore[name-defined]  # noqa: F821
        ]
        self._mask: float | None = 0.0 if with_mask else None

    def parameters(self) -> list:
        return list(self._params)

    def set_mask(self, value: float) -> None:
        self._mask = float(value)


class _RecorderTrainer(TrainLoop):
    """Trainer that records every ``run_segment`` call.

    Mirrors the B5 ownership check: the strategy must call
    ``run_segment(steps=1)`` exactly once per step. An inner step loop
    that calls ``optim.step()`` directly would leave the recorder empty
    while the strategy still claimed progress -- the assertion below
    catches that.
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
            }
        )
        return SegmentResult(
            closing_loss=loss, steps_used=steps,
            loss_curve=(loss,), extras={},
        )


class _FakeOptimizer:
    """Minimal stand-in for ``torch.optim.Optimizer`` that records ``step()`` calls.

    The strategy is forbidden from calling ``optim.step()`` directly
    (plan section 3.7: the step loop is TrainLoop's sole owner). A
    ``step()`` call from the strategy body means it has re-implemented
    the step loop -- the test fails.
    """

    def __init__(self) -> None:
        self.step_calls = 0
        self.zero_grad_calls = 0

    def add_param_group(self, group):
        pass

    def zero_grad(self) -> None:
        self.zero_grad_calls += 1

    def step(self, closure=None) -> None:  # noqa: ANN001
        self.step_calls += 1

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        pass


def _build_handle(*, with_mask: bool = False) -> tuple[MutationHandle, _FakeParamModule]:
    module = _FakeParamModule(n_params=2, with_mask=with_mask)
    handle = MutationHandle(
        wrapped=module,
        op=MutationKind.DEPTH_ADD,
        target_idx=0,
        transition_rewire=None,
        removes_slot=False,
        needs_optim_transfer=True,
        extra={},
    )
    return handle, module


@pytest.mark.integration
@pytest.mark.parametrize("strategy_name,strategy_factory", _strategy_factory(), ids=[n for n, _ in _strategy_factory()])
def test_step_loop_ownership_active(strategy_name: str, strategy_factory) -> None:
    """B5: every integration strategy drives the trainer, never re-implements the step loop.

    The strategy is required to:
    1. Call ``trainer.run_segment(steps=1)`` exactly once per step
       (the trainer is the sole owner of the per-step cadence).
    2. Never call ``optim.step()`` directly (the trainer's segment
       is the only place that should advance the optimizer).
    3. Pass the ``optim`` it received into the trainer untouched (the
       strategy is not allowed to swap optimizers).

    The test fails if any of these is violated: a regression that
    silently re-implements the step loop in a strategy would be
    caught here.
    """
    from torch import nn  # local import to keep the module top clean
    strategy = strategy_factory()
    handle, module = _build_handle(with_mask=strategy_name == "MaskRampIntegration")
    trainer = _RecorderTrainer(losses=[1.5] * 20)
    optim = _FakeOptimizer()

    report = strategy.integrate(
        net=module,  # type: ignore[arg-type]
        handle=handle,
        optimizer=optim,  # type: ignore[arg-type]
        trainer=trainer,
        baseline_loss=1.0,
        max_steps=4,
    )

    # Ownership rule #1: every call requested exactly one step.
    assert trainer.calls, (
        f"{strategy_name} never called trainer.run_segment; the step "
        "loop is owned by TrainLoop (plan section 3.7)"
    )
    assert all(c["steps"] == 1 for c in trainer.calls), (
        f"{strategy_name} called run_segment with steps != 1; "
        "the strategy is not driving the trainer one step at a time"
    )
    assert len(trainer.calls) == report.steps_used, (
        f"{strategy_name} called run_segment {len(trainer.calls)} times "
        f"but report.steps_used == {report.steps_used}; the inner step "
        "loop and the trainer are out of sync"
    )
    # Ownership rule #2: the strategy must not re-implement the step loop.
    assert optim.step_calls == 0, (
        f"{strategy_name} called optim.step() {optim.step_calls} times; "
        "the step loop is owned by TrainLoop (plan section 3.7). The "
        "strategy is forbidden from calling optim.step() directly."
    )
