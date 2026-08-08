"""Plan §C -- ``build_graph`` must accept a ``batch_plan_fn`` and thread
it through to the wired ``GrowthControllerImpl`` instance.

The previous version of plan §C only added the constructor kwarg on
``GrowthControllerImpl``; ``build_growth_controller`` and ``build_graph``
did not accept it, so production ``scripts/grow.py`` runs had a live
``GrowthControllerImpl._batch_plan_fn == None`` and the post-commit
hook was a no-op. This test pins the wire at the ``build_graph``
boundary so the campaign layer's closure (e.g. an
``autofit_batch_plan``-driven re-probe) reaches the controller.

A ``None`` ``batch_plan_fn`` is the production-safe default: callers
that pre-date §C keep working with a no-op hook.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest
from evolutionai.orchestration import wiring


class _StubTrainLoop:
    """Minimal stand-in for ``TrainLoopImpl`` so ``build_graph`` can
    skip its corpus-driven factory path."""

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
def test_build_graph_defaults_batch_plan_fn_to_none() -> None:
    """When the caller does not supply ``batch_plan_fn`` (the common
    pre-§C path), ``build_graph`` must not raise; the wired controller
    gets a ``None`` hook so the post-commit branch short-circuits."""

    session = wiring.build_graph(
        _minimal_config(),
        train_loop=_StubTrainLoop(),  # type: ignore[arg-type]
    )

    assert session.growth_controller._batch_plan_fn is None


@pytest.mark.unit
def test_build_graph_threads_batch_plan_fn_to_controller() -> None:
    """When supplied, ``batch_plan_fn`` MUST reach the wired
    ``GrowthControllerImpl._batch_plan_fn`` so the controller invokes
    it after every successful commit. Otherwise the production hook
    silently no-ops and the campaign never re-probes."""

    captured: list[Any] = []

    def fn(net) -> None:
        captured.append(net)

    session = wiring.build_graph(
        _minimal_config(),
        train_loop=_StubTrainLoop(),  # type: ignore[arg-type]
        batch_plan_fn=fn,
    )

    assert session.growth_controller._batch_plan_fn is fn