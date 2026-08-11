"""SPEC ``masked_block_factory`` -- ``build_graph`` must accept the
seam and thread it through to the wired ``GrowthControllerImpl``.

Mirrors ``test_build_graph_batch_plan_fn.py``'s pattern exactly for
the analogous ``masked_block_factory`` DI seam
(``SPEC_growth_controller_masked_block_factory_seam.md``, §3.4): this
is the OUTERMOST layer of the three-hop chain
(``build_graph`` -> ``build_growth_controller`` ->
``GrowthControllerImpl``) and the only layer `run_kosu_a.py`'s
`KosuADriver` actually calls -- without this test, a regression here
would silently strand the seam for every real experiment driver.
"""

from __future__ import annotations

from typing import Any

import pytest
from evolutionai.model.wrappers.masked_block import MaskedBlock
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
def test_build_graph_defaults_masked_block_factory_to_real_class() -> None:
    """When the caller does not supply ``masked_block_factory`` (every
    production run), ``build_graph`` must not raise, and the wired
    controller's fallback must be the real ``MaskedBlock`` -- byte-
    identical to pre-seam behaviour."""

    session = wiring.build_graph(
        _minimal_config(),
        train_loop=_StubTrainLoop(),  # type: ignore[arg-type]
    )

    assert session.growth_controller._masked_block_factory is MaskedBlock


@pytest.mark.unit
def test_build_graph_threads_masked_block_factory_to_controller() -> None:
    """When supplied, ``masked_block_factory`` MUST reach the wired
    ``GrowthControllerImpl._masked_block_factory`` -- this is the exact
    seam `run_kosu_a.py`'s ``KosuADriver`` (and this experiment's own
    driver) relies on. A regression here silently strands the seam for
    every real experiment, even though the inner two layers' own tests
    would still pass."""

    captured: list[Any] = []

    def spy(**kwargs: object) -> MaskedBlock:
        captured.append(kwargs)
        return MaskedBlock(**kwargs)  # type: ignore[arg-type]

    session = wiring.build_graph(
        _minimal_config(),
        train_loop=_StubTrainLoop(),  # type: ignore[arg-type]
        masked_block_factory=spy,
    )

    assert session.growth_controller._masked_block_factory is spy
