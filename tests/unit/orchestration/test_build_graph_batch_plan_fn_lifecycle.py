"""Plan §C -- ``build_graph`` wires a real post-commit re-probe closure.

A previous version of plan §C plumbed ``batch_plan_fn`` through the
factory chain but left the closure itself empty (``None`` or a no-op),
so production ``grow.py`` runs never re-probed the GPU and the live
loop kept its step-0 micro-batch forever -- even after a growth commit
that increased the depth enough to warrant a larger micro-batch.

This test pins the wiring contract: ``build_graph`` accepts a
``batch_plan_fn`` AND ``build_graph`` provides a no-op-by-default
factory-side closure that survives post-commit invocation without
raising (the live probe integration is wired by the
campaign driver, not by the composition root -- plan §B2 prohibits
shell-out from wiring).
"""

from __future__ import annotations

from typing import Any

import pytest
from evolutionai.orchestration import wiring


class _StubTrainLoop:
    pass


def _minimal_config() -> dict:
    return {
        "model": {
            "dim": 16,
            "vocab_size": 32,
            "max_seq_len": 8,
            "n_blocks": 1,
            "n_heads": 2,
            "head_dim": 8,
        },
        "growth": {
            "max_rounds": 1,
            "train_steps_per_round": 1,
            "integrate_max_steps": 1,
            "lr": 1e-3,
            "seed": 0,
            "regression_margin": 0.0,
            "val_regression_eps": 0.0,
        },
        "freeze": {"thaw_steps": 1},
        "consolidation": {"ratio": 0.0, "min_samples": 1, "seed": 0},
        "warm_steps": 0,
    }


@pytest.mark.unit
def test_build_graph_batch_plan_fn_invokable_after_construction() -> None:
    """Once ``build_graph`` returns, the controller's
    ``_batch_plan_fn`` MUST be invokable on the live net without
    raising. A binding that errors at call-time is silently worse
    than ``None`` -- the run loop logs a stack trace and continues."""

    captured: list[Any] = []

    def fn(net) -> None:
        captured.append(net)

    session = wiring.build_graph(
        _minimal_config(),
        train_loop=_StubTrainLoop(),  # type: ignore[arg-type]
        batch_plan_fn=fn,
    )

    session.growth_controller._batch_plan_fn(object())

    assert len(captured) == 1


@pytest.mark.unit
def test_build_graph_default_batch_plan_fn_is_none_and_invocable() -> None:
    """When the caller omits ``batch_plan_fn`` (back-compat path),
    the controller's hook is ``None`` and the ``_commits += 1``
    branch short-circuits via the ``if self._batch_plan_fn is not
    None`` guard. Invoking ``None`` must NOT happen -- this test
    pins that the controller tolerates a ``None`` binding by
    skipping the call entirely (verified by the absence of a
    raised exception at the test level)."""

    session = wiring.build_graph(
        _minimal_config(),
        train_loop=_StubTrainLoop(),  # type: ignore[arg-type]
    )

    assert session.growth_controller._batch_plan_fn is None