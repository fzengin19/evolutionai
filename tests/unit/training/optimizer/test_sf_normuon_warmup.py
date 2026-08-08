"""sf_normuon eta-ramp: standard warmup policy (growth-autonomy work).

Locks the 2026-07-02 standard (No Knob Creep -- fixed constants, no
flags):

* FULL-NET build -> NO ramp (``warmup=0``): the committed base eta is
  swept and validated without one; changing that silently would poison
  the sweep-vs-run consistency.
* ISLAND build (``new_params`` supplied -- the freshly docked block
  after a growth commit) -> ``NEW_BLOCK_WARMUP_STEPS`` linear eta ramp.
  The island optimizer is rebuilt at every commit, so every new block
  automatically gets its own fresh ramp.
* The ramp is the PAPER's form: eta_t = eta * min(1, t/warmup), with
  the averaging weights c_t = eta_t^2 / sum(eta_i^2) consuming the
  ramped value (warmup steps are down-weighted in X).

The exact-magnitude lock uses the NorMuon 2D identity: the Z-step norm
is ``0.2 * eta_t * sqrt(m*n)`` EXACTLY (``eta_hat = 0.2 * eta_t *
sqrt(m*n) / ||P_hat||`` applied to ``P_hat``), independent of the
gradient's contents -- so the ramp trajectory is measurable without
tolerance games.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from evolutionai.training.optimizer.sf_normuon import (
    NEW_BLOCK_WARMUP_STEPS,
    SFNorMuonFactory,
)


class _TwoLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 8, bias=False)
        self.fc2 = nn.Linear(8, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def _step_with_constant_grad(net: nn.Module, opt) -> None:
    for p in net.parameters():
        p.grad = torch.ones_like(p)
    opt.step()


@pytest.mark.unit
def test_full_net_build_has_no_ramp() -> None:
    net = _TwoLayer()
    opt = SFNorMuonFactory().build(net, lr=0.01)
    assert all(int(g["warmup"]) == 0 for g in opt.param_groups)


@pytest.mark.unit
def test_island_build_gets_the_standard_ramp() -> None:
    net = _TwoLayer()
    opt = SFNorMuonFactory().build(
        net, lr=0.01, new_params={id(net.fc2.weight)},
    )
    assert all(
        int(g["warmup"]) == NEW_BLOCK_WARMUP_STEPS for g in opt.param_groups
    )
    # Island-seam contract unchanged: ONLY the new params are updated.
    params = [p for g in opt.param_groups for p in g["params"]]
    assert params == [net.fc2.weight]


@pytest.mark.unit
def test_explicit_warmup_overrides_both_policies() -> None:
    net = _TwoLayer()
    full = SFNorMuonFactory(warmup=7).build(net, lr=0.01)
    island = SFNorMuonFactory(warmup=7).build(
        net, lr=0.01, new_params={id(net.fc2.weight)},
    )
    assert all(int(g["warmup"]) == 7 for g in full.param_groups)
    assert all(int(g["warmup"]) == 7 for g in island.param_groups)


@pytest.mark.unit
def test_ramp_trajectory_is_linear_then_flat() -> None:
    """Per-step Z displacement of a 2D matrix is EXACTLY
    ``0.2 * eta * min(1, t/warmup) * sqrt(m*n)`` (wd=0)."""
    torch.manual_seed(0)
    net = _TwoLayer()
    eta, warmup = 0.01, 4
    opt = SFNorMuonFactory(warmup=warmup).build(
        net, lr=eta, new_params={id(p) for p in net.parameters()},
        weight_decay=0.0,
    )
    w = net.fc1.weight
    sqrt_mn = float(w.numel()) ** 0.5
    prev_z = w.detach().clone()
    for t in range(1, 7):
        _step_with_constant_grad(net, opt)
        z = opt.state[w]["z"]
        step_norm = float(torch.linalg.norm(z - prev_z))
        expected = 0.2 * eta * min(1.0, t / warmup) * sqrt_mn
        assert step_norm == pytest.approx(expected, rel=1e-4), (t, step_norm)
        prev_z = z.clone()


@pytest.mark.unit
def test_no_ramp_matches_explicit_zero_warmup_byte_exact() -> None:
    """The default full-net build is BYTE-IDENTICAL to warmup=0: the
    policy change cannot silently perturb the swept-eta base run."""
    torch.manual_seed(1)
    net_a = _TwoLayer()
    torch.manual_seed(1)
    net_b = _TwoLayer()
    opt_a = SFNorMuonFactory().build(net_a, lr=0.01)
    opt_b = SFNorMuonFactory(warmup=0).build(net_b, lr=0.01)
    for _ in range(3):
        _step_with_constant_grad(net_a, opt_a)
        _step_with_constant_grad(net_b, opt_b)
    for pa, pb in zip(net_a.parameters(), net_b.parameters(), strict=True):
        assert torch.equal(pa, pb)
