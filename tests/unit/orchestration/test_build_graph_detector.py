"""Plan §C.3 -- ``build_graph`` must accept a ``detector`` override and
thread it through to the wired ``GrowthControllerImpl`` instance.

``detector`` follows the same override shape as ``optimizer_factory`` /
``batch_plan_fn``: ``None`` (the default) builds the config-driven
``SlopeSaturationDetector`` (the production saturation policy); a
supplied detector is injected verbatim so an experiment harness can swap
the stop policy (a stop-after-N-grows subclass) IN-PROCESS without adding
any experiment-control logic to the engine.
"""

from __future__ import annotations

import pytest
from collections.abc import Sequence

from evolutionai.core.interfaces.growth import SaturationDetector
from evolutionai.growth.saturation_detector import SlopeSaturationDetector
from evolutionai.orchestration import wiring


class _StubTrainLoop:
    """Minimal stand-in for ``TrainLoopImpl`` so ``build_graph`` can skip
    its corpus-driven factory path."""

    pass


class _StubDetector(SaturationDetector):
    """A trivial detector standing in for an experiment harness's
    stop-after-N-grows subclass."""

    def should_grow(self, *, history: Sequence[float]) -> bool:
        return False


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
def test_build_graph_defaults_detector_to_slope() -> None:
    """When the caller does not supply ``detector`` (the production
    path), ``build_graph`` builds the config-driven
    ``SlopeSaturationDetector`` and wires it into the controller."""

    session = wiring.build_graph(
        _minimal_config(),
        train_loop=_StubTrainLoop(),  # type: ignore[arg-type]
    )

    assert isinstance(session.detector, SlopeSaturationDetector)
    assert session.growth_controller._detector is session.detector


@pytest.mark.unit
def test_build_graph_threads_detector_to_controller() -> None:
    """When supplied, ``detector`` MUST reach the wired
    ``GrowthControllerImpl._detector`` verbatim so the harness's stop
    policy drives the engine's OWN saturation hook."""

    stub = _StubDetector()

    session = wiring.build_graph(
        _minimal_config(),
        train_loop=_StubTrainLoop(),  # type: ignore[arg-type]
        detector=stub,
    )

    assert session.growth_controller._detector is stub
    assert session.detector is stub
