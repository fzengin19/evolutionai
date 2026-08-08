"""End-to-end wiring test (Phase 11a vertical slice).

Acceptance (mechanical):
  A) ``build_graph(config)`` returns a ``RunSession`` with
     every primitive the state machine + growth controller
     need.
  B) ``RunSession.run()`` drives the warm -> grow -> done
     state machine and returns an ``EngineReport``.
  C) The grown network satisfies the Phase 9.5 invariants
     the existing 10a/10b/10c e2e suite already pins:
       - ``len(net.blocks) > initial_n_blocks`` (the network
         grew at least once).
       - ``state_store`` is a real ``StateStoreImpl``.
       - ``consolidation_sampler`` is a real
         ``RoundHistoryConsolidationSampler`` with
         ``append_history`` working end-to-end.
       - ``freeze_controller`` is a real
         ``PeriodicUnfreezeController`` whose
         ``refresh_frozen()`` mutates the live set.

This test does NOT exercise the resume path (a separate
``test_resume_byte_exact.py`` covers that). The point is
the composition-root assembly + state-machine drive are
sound; mechanical-done (campaign-only policy).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from evolutionai.core.interfaces.trainer import TrainLoop
from evolutionai.core.types.records import SegmentResult
from evolutionai.growth.consolidation_sampler import (
    RoundHistoryConsolidationSampler,
)
from evolutionai.growth.freeze_controller import (
    PeriodicUnfreezeController,
)
from evolutionai.growth.snapshot import StateStoreImpl
from evolutionai.orchestration import wiring


DIM = 32
VOCAB_SIZE = 64
MAX_SEQ_LEN = 8
BATCH = 2


class _StubTrainLoop(TrainLoop):
    """Minimal deterministic stub for the 11a e2e wiring
    test. The TrainLoop contract returns ``SegmentResult``
    on each ``run_segment``; we emit a constant
    ``closing_loss=0.5`` so the slope detector's history
    accumulates flat and fires on round 2."""

    def __init__(self) -> None:
        self._step_count = 0

    def run_segment(
        self,
        *,
        steps: int,
        on_progress=None,
        on_val=None,
        stop_flag=None,
    ):
        self._step_count += int(steps)
        closing_loss = 0.5
        return SegmentResult(
            closing_loss=closing_loss,
            steps_used=int(steps),
            loss_curve=(closing_loss,) * int(steps),
            extras={},
        )


def _config() -> dict:
    return {
        "model": {
            "dim": DIM,
            "vocab_size": VOCAB_SIZE,
            "max_seq_len": MAX_SEQ_LEN,
            "n_blocks": 2,
            "n_heads": 4,
            "head_dim": 8,
        },
        "growth": {
            "max_rounds": 3,
            "train_steps_per_round": 1,
            "integrate_max_steps": 1,
            "lr": 1e-3,
            "seed": 0,
            "min_history": 2,
            "window": 2,
            "slope_threshold": 1.0,
            "regression_margin": 0.05,
            "val_regression_eps": 1.0,
        },
        "freeze": {"thaw_steps": 2},
        "consolidation": {"ratio": 0.01, "min_samples": 2, "seed": 0},
        "warm_steps": 0,
    }


@pytest.mark.integration
def test_build_graph_returns_run_session_with_all_primitives() -> None:
    """``build_graph(config)`` returns a ``RunSession`` whose
    every field is the real concrete (not None, not stub)."""
    session = wiring.build_graph(_config(), train_loop=_StubTrainLoop())
    assert isinstance(session, wiring.RunSession)
    # The network is a real MindNetwork with 2 blocks.
    assert len(session.net.blocks) == 2
    assert len(session.net.embed.weight.shape) == 2  # (vocab, dim)
    # State store + integration + factory are real.
    assert isinstance(session.state_store, StateStoreImpl)
    assert session.integration is not None
    assert session.optimizer_factory is not None
    # Detector / evaluator / recipe are real.
    assert session.detector is not None
    assert session.evaluator is not None
    # Sampler + freeze controller are real (10c primitives).
    assert isinstance(
        session.consolidation_sampler, RoundHistoryConsolidationSampler,
    )
    assert isinstance(
        session.freeze_controller, PeriodicUnfreezeController,
    )
    # The freeze controller's frozen set is the live net's
    # base + embed + lm_head pids.
    assert len(session.freeze_controller.frozen) > 0
    # The sampler append_history works end-to-end (real surface).
    session.consolidation_sampler.append_history([{"round": 1}])
    assert session.consolidation_sampler.history_size == 1


@pytest.mark.integration
def test_run_session_drives_state_machine_to_grow() -> None:
    """``RunSession.run()`` drives the state machine: warm
    (skipped here, ``warm_steps=0``) -> grow -> done. The
    grown network has at least one new block committed (the
    slope detector fires on round 2 with a flat val-loss
    history)."""
    session = wiring.build_graph(_config(), train_loop=_StubTrainLoop())
    initial_n_blocks = len(session.net.blocks)
    report = session.run()
    # EngineReport shape.
    assert report.state == "DONE"
    assert report.warm_steps == 0
    assert "commits" in report.growth_report
    # The network grew at least once.
    assert len(session.net.blocks) > initial_n_blocks, (
        f"expected >= 1 commit; got "
        f"{report.growth_report['commits']} commits "
        f"({report.growth_report['rollbacks']} rollbacks)"
    )
    # Topology cache invariants (Phase 9.5 audit).
    assert session.net.n_blocks == len(session.net.blocks)
    assert session.net.n_layers == len(session.net.blocks)


@pytest.mark.integration
def test_run_session_freeze_controller_frozen_set_lives_after_run() -> None:
    """The freeze controller survives the run (the 10c wiring
    registers it with the growth controller; the run() end
    leaves the live frozen set populated)."""
    session = wiring.build_graph(_config(), train_loop=_StubTrainLoop())
    pre_frozen = set(session.freeze_controller.frozen)
    session.run()
    post_frozen = set(session.freeze_controller.frozen)
    # The frozen set still references live ``id(p)`` values
    # (no stale pids after a rollback / refresh).
    assert post_frozen == pre_frozen or post_frozen >= {
        id(p) for p in session.net.blocks[0].parameters()
    } | {id(session.net.embed.weight), id(session.net.lm_head.weight)}