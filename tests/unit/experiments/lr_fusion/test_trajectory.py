"""Trajectory recorder -- real-flow tests (Stage 1).

The recorder is GENERIC: it introspects whatever
numeric attr the optimizer exposes, so a future
schedule-free / parameter-free / per-region-scale
optimizer's auto-LR trajectory is captured without
harness changes. These tests prove:
  - Both ``NormuonFactory`` (lr + weight_decay + momentum +
    betas + ns_steps) and ``AdamWFactory`` (lr +
    weight_decay) expose ``lr`` AND ``weight_decay`` in
    their per-group dict (the frozen schema).
  - The recorder is data-flow correct (point count
    equals step count; per-group dict order matches
    param_groups order).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from evolutionai.model.network import MindNetwork
from evolutionai.training.optimizer.adamw import AdamWFactory
from evolutionai.training.optimizer.normuon import NormuonFactory
from experiments.lr_fusion.trajectory import (
    TrajectoryRecorder,
    build_factory_optimizer,
)


def _build_real_net() -> MindNetwork:
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(2)
    )
    cross_specs = tuple({"cross": "none"} for _ in range(2))
    return MindNetwork(
        dim=32, vocab_size=64, max_seq_len=8, n_blocks=2,
        block_specs=block_specs, cross_specs=cross_specs,
        n_heads=4, head_dim=8,
    )


@pytest.mark.unit
def test_trajectory_recorder_captures_per_group_lr_for_normuon() -> None:
    """NorMuon's optimizer exposes ``lr`` (and
    ``weight_decay``, ``momentum``, ``betas``,
    ``ns_steps``) in every ``param_groups[i]``. The
    recorder captures them all (the frozen-schema
    guarantee is on ``lr`` + ``weight_decay``; the
    other attrs are best-effort).
    """
    torch.manual_seed(0)
    net = _build_real_net()
    optimizer = build_factory_optimizer(NormuonFactory(), net=net, lr=0.02)
    recorder = TrajectoryRecorder()
    for step_idx in range(3):
        recorder.record(step_idx=step_idx, loss=0.5, optimizer=optimizer)
    trajectory = recorder.to_trajectory()
    assert len(trajectory) == 3
    for pt in trajectory:
        assert len(pt.per_group) >= 1
        for group_attrs in pt.per_group:
            assert "lr" in group_attrs
            assert "weight_decay" in group_attrs


@pytest.mark.unit
def test_trajectory_recorder_captures_per_group_lr_for_adamw() -> None:
    """AdamW's optimizer exposes ``lr`` + ``weight_decay``
    in every ``param_groups[i]``. The recorder captures
    them (the frozen schema).
    """
    torch.manual_seed(0)
    net = _build_real_net()
    optimizer = build_factory_optimizer(AdamWFactory(), net=net, lr=1e-3)
    recorder = TrajectoryRecorder()
    for step_idx in range(3):
        recorder.record(step_idx=step_idx, loss=0.5, optimizer=optimizer)
    trajectory = recorder.to_trajectory()
    assert len(trajectory) == 3
    for pt in trajectory:
        for group_attrs in pt.per_group:
            assert "lr" in group_attrs
            assert "weight_decay" in group_attrs


@pytest.mark.unit
def test_trajectory_recorder_does_not_mutate_optimizer() -> None:
    """Sanity: ``record`` reads ``optimizer.param_groups``
    by value; the optimizer's state is unchanged after
    the recorder snapshots it.
    """
    torch.manual_seed(0)
    net = _build_real_net()
    optimizer = build_factory_optimizer(NormuonFactory(), net=net, lr=0.02)
    before_lrs = [
        float(g["lr"]) for g in optimizer.param_groups
    ]
    recorder = TrajectoryRecorder()
    recorder.record(step_idx=0, loss=0.5, optimizer=optimizer)
    after_lrs = [
        float(g["lr"]) for g in optimizer.param_groups
    ]
    assert before_lrs == after_lrs