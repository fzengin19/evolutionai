"""GrowthController._refresh_optimizer must PRESERVE live optimizer state (task 2).

The old code did ``optim.state = fresh.state`` where ``fresh`` is a freshly built
optimizer with EMPTY state -- so every commit wiped the island's SFNorMuon
accumulators (m, v, z, x, y, s, step), cold-restarting the optimizer each round.
The fix keeps ``optim.state`` and prunes only entries for dropped params.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from evolutionai.growth.growth_controller import GrowthControllerImpl
from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory

_SF_KEYS = {"x", "y", "z", "s", "m", "v", "step"}


class _TwoLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 4)   # base
        self.fc2 = nn.Linear(4, 4)   # island

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x))


def _step(net: _TwoLayer, optim) -> None:
    logits = net(torch.randn(2, 8))
    nn.functional.cross_entropy(logits, torch.randint(0, 4, (2,))).backward()
    optim.step()
    optim.zero_grad(set_to_none=True)


@pytest.mark.unit
def test_refresh_optimizer_preserves_island_sf_normuon_state() -> None:
    torch.manual_seed(0)
    net = _TwoLayer()
    island = [net.fc2.weight, net.fc2.bias]
    factory = SFNorMuonFactory()
    optim = factory.build(net, lr=0.01, new_params={id(p) for p in island})

    for _ in range(3):        # build up real optimizer state on the island
        _step(net, optim)
    w_state = optim.state[net.fc2.weight]
    assert _SF_KEYS.issubset(w_state.keys()), f"precondition: {sorted(w_state)}"
    step_before = int(w_state["step"])
    z_before = w_state["z"].clone()
    assert step_before >= 3

    # White-box: _refresh_optimizer only reads _net / _optimizer_factory / _config.
    ctrl = object.__new__(GrowthControllerImpl)
    ctrl._net = net
    ctrl._optimizer_factory = factory
    ctrl._config = SimpleNamespace(lr=0.01, weight_decay=0.0)
    ctrl._refresh_optimizer(optim, island)

    # State PRESERVED (not wiped): same keys, same step count, same z iterate.
    assert net.fc2.weight in optim.state, "island state was WIPED by refresh"
    kept = optim.state[net.fc2.weight]
    assert _SF_KEYS.issubset(kept.keys()), f"keys lost on refresh: {sorted(kept)}"
    assert int(kept["step"]) == step_before, "step counter was reset (cold restart)"
    assert torch.equal(kept["z"], z_before), "z iterate was reset"

    # Can step WITHOUT reinitializing: the counter CONTINUES (step_before+1),
    # not restart at 1 (which is what the wiping code produced).
    _step(net, optim)
    assert int(optim.state[net.fc2.weight]["step"]) == step_before + 1


@pytest.mark.unit
def test_refresh_optimizer_prunes_dropped_param_state() -> None:
    """State for params NOT in the refreshed grouping is pruned (no leak), while
    island state survives."""
    torch.manual_seed(0)
    net = _TwoLayer()
    factory = SFNorMuonFactory()
    # Start with the WHOLE net optimized so base params also have state.
    optim = factory.build(net, lr=0.01)
    for _ in range(2):
        _step(net, optim)
    assert net.fc1.weight in optim.state   # base param has state

    ctrl = object.__new__(GrowthControllerImpl)
    ctrl._net = net
    ctrl._optimizer_factory = factory
    ctrl._config = SimpleNamespace(lr=0.01, weight_decay=0.0)
    ctrl._refresh_optimizer(optim, [net.fc2.weight, net.fc2.bias])   # island only

    kept_ids = {id(p) for g in optim.param_groups for p in g["params"]}
    assert id(net.fc1.weight) not in kept_ids                 # base dropped from groups
    assert net.fc1.weight not in optim.state                  # ...and its state pruned
    assert net.fc2.weight in optim.state                      # island state kept
