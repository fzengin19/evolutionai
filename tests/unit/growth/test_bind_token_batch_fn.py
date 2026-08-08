"""Plan §B1 -- ``GrowthControllerImpl.bind_token_batch_fn`` runtime setter.

The controller's ``_token_batch_fn`` was private + constructor-only, so
``apply_batch_plan`` could not re-bind it after the controller was built.
This test pins the new public surface: a setter that swaps the closure in
place, ready for the next ``run()`` cycle to invoke.

Scope intentionally narrow: only the binding contract. Full controller
behaviour (run loop, identity_check, rollback) is exercised by
``tests/integration/growth``.
"""

from __future__ import annotations

from typing import Callable

import pytest
from evolutionai.growth.growth_controller import GrowthControllerImpl
from evolutionai.growth.saturation_detector import StepBudgetSaturationDetector


@pytest.fixture
def controller() -> GrowthControllerImpl:
    """A controller wired with the minimum viable dependencies.

    We only need the binding contract, not a working run loop, so we
    pass a no-op token_batch_fn and let the rest default. This keeps the
    test free from any ``MindNetwork`` / ``Optimizer`` setup noise."""

    def _initial(seed: int):  # pragma: no cover - replaced by setter
        raise AssertionError("initial _token_batch_fn must not be called here")

    return GrowthControllerImpl(
        net=None,  # type: ignore[arg-type]
        train_loop=None,  # type: ignore[arg-type]
        optimizer_factory=None,  # type: ignore[arg-type]
        state_store=None,  # type: ignore[arg-type]
        integration=None,  # type: ignore[arg-type]
        token_batch_fn=_initial,
        detector=StepBudgetSaturationDetector(every_n_steps=10_000),
    )


@pytest.mark.unit
def test_bind_token_batch_fn_replaces_the_active_closure(
    controller: GrowthControllerImpl,
) -> None:
    """After ``bind_token_batch_fn`` is called, subsequent invocations on
    the controller (e.g. inside ``run()`` or ``_identity_check``) must
    reach the NEW closure, not the original constructor-injected one."""

    calls: list[int] = []

    def _new(seed: int) -> None:
        calls.append(seed)

    controller.bind_token_batch_fn(_new)
    controller._token_batch_fn(42)  # simulating what run() does internally

    assert calls == [42]


@pytest.mark.unit
def test_bind_token_batch_fn_can_be_called_repeatedly(
    controller: GrowthControllerImpl,
) -> None:
    """Repeated calls must overwrite, not stack. This is the contract
    ``apply_batch_plan`` relies on: post-commit growth re-probing produces
    a new closure each round, and only the latest one stays bound."""

    first_calls: list[int] = []
    second_calls: list[int] = []

    def _first(seed: int) -> None:
        first_calls.append(seed)

    def _second(seed: int) -> None:
        second_calls.append(seed)

    controller.bind_token_batch_fn(_first)
    controller.bind_token_batch_fn(_second)
    controller._token_batch_fn(7)

    assert first_calls == []
    assert second_calls == [7]


@pytest.mark.unit
def test_bind_token_batch_fn_accepts_any_callable_seed_to_tensor(
    controller: GrowthControllerImpl,
) -> None:
    """The setter must not constrain the closure's return type: a new
    micro-batch may need to honor a different ``vocab_size`` or
    ``seq_len`` after growth, and the controller should not have to be
    rebuilt to accept the new shape."""

    sentinel = object()

    def _returns_sentinel(seed: int) -> object:
        return sentinel

    controller.bind_token_batch_fn(_returns_sentinel)

    assert controller._token_batch_fn(0) is sentinel