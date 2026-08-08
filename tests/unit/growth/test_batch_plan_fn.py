"""Plan §C -- ``GrowthControllerImpl.batch_plan_fn`` post-commit hook.

After a successful growth commit the engine may want to re-probe the
GPU for a new micro-batch ceiling (``wiring.autofit_batch_plan``)
and propagate the resulting ``BatchPlan`` to all four consumers via
``apply_batch_plan``. The hook is injected at composition time so the
controller does NOT know about CUDA, the autofit engine, or any other
side-effecting runtime -- it only knows "after a commit, call the
closure with the live net".

These tests pin only the binding contract: a setter / constructor
parameter that the ``run()`` loop invokes once per successful commit.
The integration of ``apply_batch_plan`` into the resume path is
exercised by ``scripts/grow.py`` integration tests.
"""

from __future__ import annotations

from typing import Callable

import pytest
from evolutionai.growth.growth_controller import GrowthControllerImpl
from evolutionai.growth.saturation_detector import StepBudgetSaturationDetector


def _make_controller(
    batch_plan_fn: Callable[[object], object] | None = None,
) -> GrowthControllerImpl:
    return GrowthControllerImpl(
        net=None,  # type: ignore[arg-type]
        train_loop=None,  # type: ignore[arg-type]
        optimizer_factory=None,  # type: ignore[arg-type]
        state_store=None,  # type: ignore[arg-type]
        integration=None,  # type: ignore[arg-type]
        token_batch_fn=lambda seed: None,
        detector=StepBudgetSaturationDetector(every_n_steps=10_000),
        batch_plan_fn=batch_plan_fn,
    )


@pytest.mark.unit
def test_constructor_accepts_optional_batch_plan_fn() -> None:
    """The hook is OPTIONAL: pre-§C composition roots that never pass
    ``batch_plan_fn`` must keep working (the field stores ``None`` and
    the ``run()`` loop short-circuits)."""

    controller = _make_controller()

    assert hasattr(controller, "_batch_plan_fn")
    assert controller._batch_plan_fn is None


@pytest.mark.unit
def test_constructor_wires_supplied_batch_plan_fn() -> None:
    sentinel = object()

    def fn(net):  # pragma: no cover - binding contract only
        return sentinel

    controller = _make_controller(batch_plan_fn=fn)

    assert controller._batch_plan_fn is fn


@pytest.mark.unit
def test_batch_plan_fn_is_invokable_with_live_net() -> None:
    """The hook signature is ``(net) -> BatchPlan | None``. A
    composition root that wants to re-probe and apply passes a closure
    that captures the net + the wiring context; the controller calls it
    with the live ``MindNetwork`` after a successful commit."""

    captured_nets: list[object] = []

    def fn(net):
        captured_nets.append(net)
        return None

    controller = _make_controller(batch_plan_fn=fn)

    fake_net = object()
    controller._batch_plan_fn(fake_net)

    assert captured_nets == [fake_net]


@pytest.mark.unit
def test_batch_plan_fn_returning_none_is_a_valid_noop() -> None:
    """The hook may return ``None`` to signal "no plan change this
    round" (e.g. the probe hit the same micro-batch ceiling). The
    controller does NOT enforce a non-``None`` return -- the caller
    decides whether to mutate the live loop."""

    controller = _make_controller(batch_plan_fn=lambda net: None)

    assert controller._batch_plan_fn(object()) is None