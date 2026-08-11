"""SPEC ``masked_block_factory`` -- ``build_growth_controller`` must
accept the seam and forward it to ``GrowthControllerImpl``.

Mirrors ``test_build_growth_controller_batch_plan_fn.py``'s pattern
exactly for the analogous ``masked_block_factory`` DI seam
(``SPEC_growth_controller_masked_block_factory_seam.md``, §3.3): the
seam exists on ``GrowthControllerImpl`` itself but is unreachable from
any composition-root caller unless this middle layer also threads it.
"""

from __future__ import annotations

import pytest
from evolutionai.growth.growth_controller import GrowthControllerImpl
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.orchestration import wiring


def _dummy_token_batch_fn(seed: int):  # pragma: no cover - shape only
    raise AssertionError("not called in this test")


@pytest.mark.unit
def test_build_growth_controller_accepts_masked_block_factory_kwarg() -> None:
    """The factory function must accept ``masked_block_factory`` and
    forward it to ``GrowthControllerImpl`` -- without the kwarg an
    experiment harness has no way to reach the seam through this
    layer."""

    def spy(**kwargs: object) -> MaskedBlock:
        return MaskedBlock(**kwargs)  # type: ignore[arg-type]

    controller = wiring.build_growth_controller(
        net=None,  # type: ignore[arg-type]
        train_loop=None,  # type: ignore[arg-type]
        optimizer_factory=None,  # type: ignore[arg-type]
        state_store=None,  # type: ignore[arg-type]
        integration=None,  # type: ignore[arg-type]
        token_batch_fn=_dummy_token_batch_fn,
        masked_block_factory=spy,
        auto_wire_freeze_controller=False,
    )

    assert isinstance(controller, GrowthControllerImpl)
    assert controller._masked_block_factory is spy


@pytest.mark.unit
def test_build_growth_controller_defaults_masked_block_factory_to_real_class() -> None:
    """Back-compat: callers that omit the seam get the real
    ``MaskedBlock``, resolved by ``GrowthControllerImpl``'s own
    fallback (§3.1) -- ``build_growth_controller`` must not duplicate
    or shadow that fallback with a different default."""

    controller = wiring.build_growth_controller(
        net=None,  # type: ignore[arg-type]
        train_loop=None,  # type: ignore[arg-type]
        optimizer_factory=None,  # type: ignore[arg-type]
        state_store=None,  # type: ignore[arg-type]
        integration=None,  # type: ignore[arg-type]
        token_batch_fn=_dummy_token_batch_fn,
        auto_wire_freeze_controller=False,
    )

    assert controller._masked_block_factory is MaskedBlock
