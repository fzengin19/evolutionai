"""Unit tests for ``NormuonFactory`` (Phase 10d island-seam contract).

Acceptance (mechanical, not campaign):
  1. With ``new_params=None`` / empty, the factory returns an
     optimizer whose ``param_groups`` contain EVERY parameter
     of the network (the warm-up / pre-growth phase).
  2. With ``new_params`` populated (a ``set[int]`` of
     ``id(parameter)`` values), the factory returns an
     optimizer whose ``param_groups`` contain ONLY those
     parameters -- the base parameters are NOT in
     ``param_groups`` (Phase 10d island-seam).
  3. ``optimizer.step()`` with a non-zero gradient on a
     base parameter does NOT modify the base parameter
     (the optimizer does not see it).
  4. ``optimizer.step()`` with a non-zero gradient on a
     new parameter DOES modify the new parameter (the
     NorMuon update path runs).

The new ``new_params`` shape is ``set[int]`` (Python ``id``
values) per the contract that
``GrowthControllerImpl._refresh_optimizer`` uses:
``new_params=set(id(p) for p in island_params)``.

Caveat (campaign-only): whether NorMuon's Newton-Schulz
update beats AdamW on the EvolutionAI long-horizon growth
task is a CAMPAIGN question. Phase 10d proves the mechanical
island-seam + step() integration; the campaign operator
tightens the knobs.

Related bug fixed in 10d: pre-Phase-10d ``NormuonFactory``
returned ``[{params: old, ...}, {params: new, ...}]`` which
PyTorch's ``Optimizer.__init__`` flattened into a single
group containing both old + new (``group_tag`` was lost).
That meant base params were effectively in the optimizer's
param-groups and the island-seam invariant was NOT enforced.
The 10d fix: return a single group containing only the
``new_params``. AdamW has the same latent bug but is left
alone per user direction (Phase 10d scope is NorMuon only).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from evolutionai.training.optimizer.normuon import NormuonFactory


class _TwoLayer(nn.Module):
    """fc1 = base, fc2 = island. Same shape as the
    controller's growth model."""

    def __init__(self, dim_in: int = 8, dim_mid: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim_in, dim_mid)
        self.fc2 = nn.Linear(dim_mid, dim_mid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x))


@pytest.mark.unit
def test_normuon_factory_empty_new_params_optimizes_all() -> None:
    """No ``new_params`` -> the factory returns a single
    optimizer over ALL parameters (the warm-up /
    pre-growth state).
    """
    net = _TwoLayer()
    opt = NormuonFactory().build(net, lr=0.02)
    assert len(opt.param_groups) == 1
    in_groups = {id(p) for g in opt.param_groups for p in g["params"]}
    all_ids = {id(p) for p in net.parameters()}
    assert in_groups == all_ids


@pytest.mark.unit
def test_normuon_factory_island_excludes_base_from_param_groups() -> None:
    """``new_params`` set -> the factory returns an optimizer
    whose ``param_groups`` contain ONLY the island
    parameters. The base parameters (``fc1`` here) are NOT
    in any ``param_group`` -- this is the Phase 10d
    island-seam contract.
    """
    net = _TwoLayer()
    new_ids = {id(net.fc2.weight), id(net.fc2.bias)}
    opt = NormuonFactory().build(net, lr=0.02, new_params=new_ids)
    assert len(opt.param_groups) == 1
    in_groups = {id(p) for g in opt.param_groups for p in g["params"]}
    # Island params are present.
    assert new_ids <= in_groups
    # Base params are NOT present.
    base_ids = {id(net.fc1.weight), id(net.fc1.bias)}
    assert not (base_ids & in_groups)


@pytest.mark.unit
def test_normuon_factory_step_does_not_touch_base() -> None:
    """Even if a base parameter carries a non-zero gradient
    the ``optimizer.step()`` does NOT modify it (the base
    is not in any param_group). The Phase 10d island-seam
    invariant is byte-exact at the optimizer level.
    """
    net = _TwoLayer()
    new_ids = {id(net.fc2.weight), id(net.fc2.bias)}
    opt = NormuonFactory().build(net, lr=0.02, new_params=new_ids)
    # Forge a non-zero grad on the base parameter.
    net.fc1.weight.grad = torch.ones_like(net.fc1.weight)
    net.fc1.bias.grad = torch.ones_like(net.fc1.bias)
    fc1_w_before = net.fc1.weight.data.clone()
    fc1_b_before = net.fc1.bias.data.clone()
    opt.step()
    assert torch.equal(net.fc1.weight.data, fc1_w_before), (
        "base fc1.weight MUST be byte-equal after step() "
        "(island-seam: base is not in param_groups)"
    )
    assert torch.equal(net.fc1.bias.data, fc1_b_before), (
        "base fc1.bias MUST be byte-equal after step() "
        "(island-seam: base is not in param_groups)"
    )


@pytest.mark.unit
def test_normuon_factory_step_updates_island() -> None:
    """The island parameter (in ``param_groups``) IS updated
    by ``optimizer.step()``. The NorMuon 2D path runs the
    Newton-Schulz update; the 1D path runs the AdamW-like
    update.
    """
    net = _TwoLayer()
    new_ids = {id(net.fc2.weight), id(net.fc2.bias)}
    opt = NormuonFactory().build(net, lr=0.02, new_params=new_ids)
    # Forge a non-zero grad on the island parameter.
    net.fc2.weight.grad = torch.ones_like(net.fc2.weight)
    net.fc2.bias.grad = torch.ones_like(net.fc2.bias)
    fc2_w_before = net.fc2.weight.data.clone()
    fc2_b_before = net.fc2.bias.data.clone()
    opt.step()
    assert not torch.equal(net.fc2.weight.data, fc2_w_before), (
        "island fc2.weight MUST change after step() "
        "(2D NorMuon path: Newton-Schulz + spectral step)"
    )
    assert not torch.equal(net.fc2.bias.data, fc2_b_before), (
        "island fc2.bias MUST change after step() "
        "(1D AdamW-like path: second-moment scaling)"
    )


@pytest.mark.unit
def test_normuon_factory_handles_new_params_as_int_set() -> None:
    """The factory contract: ``new_params`` is a ``set[int]``
    (Python ``id(p)`` values), NOT ``set[Parameter]``. The
    comparison ``id(p) in new_params`` is direct (no
    ``id(q) for q in new_params`` re-mapping -- that would
    compute ``id`` of the int objects themselves and
    silently produce an empty param_group).
    """
    net = _TwoLayer()
    # Pass the int ids directly (the controller's contract).
    int_ids = {id(net.fc2.weight), id(net.fc2.bias)}
    opt = NormuonFactory().build(net, lr=0.02, new_params=int_ids)
    in_groups = {id(p) for g in opt.param_groups for p in g["params"]}
    assert int_ids <= in_groups
    assert len(opt.param_groups[0]["params"]) == 2