"""Plan §C -- ``build_growth_controller`` + ``build_graph`` must accept a
``batch_plan_fn`` and wire it into ``GrowthControllerImpl``.

Plan §C s.316-330: the post-commit re-probe hook is the composition
root's responsibility. ``wiring`` is the single wire site; the
controller itself only knows "if a hook is bound, call it after a
successful commit". A previous version accepted the constructor kwarg
but never plumbed it through the factory functions, so production
``grow.py`` runs had no hook at all and the dunder ``batch_plan_fn``
was always ``None``. This test pins the wire.

The hook is OPTIONAL (``None`` default preserves pre-§C wiring) but,
when supplied, must reach the live ``GrowthControllerImpl`` instance.
"""

from __future__ import annotations

from typing import Callable

import pytest
from evolutionai.growth.growth_controller import GrowthControllerImpl
from evolutionai.orchestration import wiring


def _dummy_token_batch_fn(seed: int):  # pragma: no cover - shape only
    raise AssertionError("not called in this test")


@pytest.mark.unit
def test_build_growth_controller_accepts_batch_plan_fn_kwarg() -> None:
    """The factory function must accept ``batch_plan_fn`` and forward
    it to ``GrowthControllerImpl``. Without the kwarg the post-commit
    re-probe cannot be wired by composition roots."""

    captured: list[object] = []

    def fn(net) -> None:
        captured.append(net)

    controller = wiring.build_growth_controller(
        net=None,  # type: ignore[arg-type]
        train_loop=None,  # type: ignore[arg-type]
        optimizer_factory=None,  # type: ignore[arg-type]
        state_store=None,  # type: ignore[arg-type]
        integration=None,  # type: ignore[arg-type]
        token_batch_fn=_dummy_token_batch_fn,
        batch_plan_fn=fn,
        auto_wire_freeze_controller=False,
    )

    assert isinstance(controller, GrowthControllerImpl)
    assert controller._batch_plan_fn is fn


@pytest.mark.unit
def test_build_growth_controller_defaults_batch_plan_fn_to_none() -> None:
    """Back-compat: callers that pre-date §C keep working with a
    ``None`` hook. The factory must not require ``batch_plan_fn``."""

    controller = wiring.build_growth_controller(
        net=None,  # type: ignore[arg-type]
        train_loop=None,  # type: ignore[arg-type]
        optimizer_factory=None,  # type: ignore[arg-type]
        state_store=None,  # type: ignore[arg-type]
        integration=None,  # type: ignore[arg-type]
        token_batch_fn=_dummy_token_batch_fn,
        auto_wire_freeze_controller=False,
    )

    assert controller._batch_plan_fn is None


@pytest.mark.unit
def test_build_growth_controller_forwards_batch_plan_fn_to_impl() -> None:
    """Sanity: the function does not merely accept the kwarg; it
    binds it on the live instance, so the ``_commits += 1`` branch
    actually invokes it."""

    sentinel = object()

    def fn(net):  # pragma: no cover - binding contract only
        return sentinel

    controller = wiring.build_growth_controller(
        net=None,  # type: ignore[arg-type]
        train_loop=None,  # type: ignore[arg-type]
        optimizer_factory=None,  # type: ignore[arg-type]
        state_store=None,  # type: ignore[arg-type]
        integration=None,  # type: ignore[arg-type]
        token_batch_fn=_dummy_token_batch_fn,
        batch_plan_fn=fn,
        auto_wire_freeze_controller=False,
    )

    assert controller._batch_plan_fn(net=None) is sentinel