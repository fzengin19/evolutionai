"""Unit tests for ``SFNorMuonFactory`` (Phase 11d Stage 2).

Mirrors ``test_normuon_island.py`` (10d) with the
schedule-free additions:

  - island-seam (base byte-frozen)
  - WD on the FAST iterate ``Z`` (Lemma 3.1)
  - X-iterate (averaged) differs from Z-iterate
    (averaging is actually happening)
  - eta is CONSTANT across steps (no decay schedule --
    the schedule-free property)
  - the optimizer leaves ``p.data`` carrying X after
    ``step()`` (the live weights the harness reads)
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from evolutionai.training.optimizer.sf_normuon import (
    SFNorMuonFactory,
)


class _TwoLayer(nn.Module):
    """fc1 = base, fc2 = island."""

    def __init__(self, dim_in: int = 8, dim_mid: int = 4) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim_in, dim_mid)
        self.fc2 = nn.Linear(dim_mid, dim_mid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x))


@pytest.mark.unit
def test_sf_normuon_factory_island_excludes_base() -> None:
    """The factory returns an optimizer whose
    ``param_groups`` contain ONLY the island
    parameters (base excluded -- island-seam).
    """
    net = _TwoLayer()
    new_ids = {id(net.fc2.weight), id(net.fc2.bias)}
    opt = SFNorMuonFactory().build(
        net, lr=0.01, new_params=new_ids,
    )
    # The island now splits into the quality-fix groups (2-D hidden weight,
    # 1-D bias with weight_decay=0); the island-seam CONTRACT is that the
    # UNION across groups is EXACTLY the island params -- base fully excluded.
    in_groups = {id(p) for g in opt.param_groups for p in g["params"]}
    assert in_groups == new_ids
    base_ids = {id(net.fc1.weight), id(net.fc1.bias)}
    assert not (base_ids & in_groups)
    # The 1-D island param (bias) must land in a no-decay group (Q1).
    bias_group = next(
        g for g in opt.param_groups if any(p.ndim < 2 for p in g["params"])
    )
    assert bias_group["weight_decay"] == 0.0


@pytest.mark.unit
def test_sf_normuon_step_does_not_touch_base() -> None:
    """Even with a non-zero grad on a base parameter
    the SFNorMuon ``step()`` does NOT modify it (the
    base is not in ``param_groups``).
    """
    net = _TwoLayer()
    new_ids = {id(net.fc2.weight), id(net.fc2.bias)}
    opt = SFNorMuonFactory().build(
        net, lr=0.01, new_params=new_ids,
    )
    net.fc1.weight.grad = torch.ones_like(net.fc1.weight)
    net.fc1.bias.grad = torch.ones_like(net.fc1.bias)
    fc1_w_before = net.fc1.weight.data.clone()
    fc1_b_before = net.fc1.bias.data.clone()
    opt.step()
    assert torch.equal(net.fc1.weight.data, fc1_w_before), (
        "base fc1.weight MUST be byte-equal after step()"
    )
    assert torch.equal(net.fc1.bias.data, fc1_b_before), (
        "base fc1.bias MUST be byte-equal after step()"
    )


@pytest.mark.unit
def test_sf_normuon_weight_decay_shrinks_z_steepest() -> None:
    """Lemma 3.1: weight decay lands on Z (the fast
    iterate). With zero gradient, ``P_hat = 0`` so
    the inner update is zero and the ONLY term in the
    Z step is ``- eta * wd * Z``. Y and X mix Z via
    fixed weights, so the magnitude of change is:
      Z shrink by factor ``eta * wd`` per step
        (the WD term itself).
      Y shrinks by factor ``(1 - beta1) * eta * wd``
        (Y = (1-beta1)Z + beta1 X; Z shrinks, X stable).
      X shrinks by factor ``c_t * eta * wd``
        (X = (1-c_t) X + c_t Z; Z shrinks, X weighted
        by c_t -- small for the first warmup steps).

    The acceptance is: with the SAME zero-gradient
    step, the relative shrinkage of ``||Z||`` MUST
    be greater than the relative shrinkage of
    ``||Y||`` AND ``||X||`` (Z is the WD target; Y
    and X inherit the change through the mixing
    coefficients, which are smaller).
    """
    net = _TwoLayer()
    # H1: weight_decay is now an explicit build arg (no longer a hidden factory
    # default); this test exercises the WD-on-Z mechanic, so it sets WD itself.
    opt = SFNorMuonFactory().build(net, lr=0.01, weight_decay=0.05)
    # First step with zero grad -- initialise state
    # buffers (Y, Z, X all == p.data at this point).
    net.fc1.weight.grad = torch.zeros_like(net.fc1.weight)
    net.fc2.weight.grad = torch.zeros_like(net.fc2.weight)
    opt.step()
    state_fc1 = opt.state[net.fc1.weight]
    state_fc2 = opt.state[net.fc2.weight]
    # Use fc2 (the 2D path has the WD-on-Z term +
    # the spectral inner; the test works for both
    # 1D and 2D since both have the same Z update).
    z_before = state_fc2["z"].abs().sum().item()
    y_before = state_fc2["y"].abs().sum().item()
    x_before = state_fc2["x"].abs().sum().item()
    # Second step with zero gradient: the only
    # change is the WD term on Z (the inner update
    # is zero because P_hat = 0).
    net.fc1.weight.grad = torch.zeros_like(net.fc1.weight)
    net.fc2.weight.grad = torch.zeros_like(net.fc2.weight)
    opt.step()
    z_after = opt.state[net.fc2.weight]["z"].abs().sum().item()
    y_after = opt.state[net.fc2.weight]["y"].abs().sum().item()
    x_after = opt.state[net.fc2.weight]["x"].abs().sum().item()
    # Relative shrinkage (positive = it shrank).
    rel_z_shrink = (z_before - z_after) / max(z_before, 1e-12)
    rel_y_shrink = (y_before - y_after) / max(y_before, 1e-12)
    rel_x_shrink = (x_before - x_after) / max(x_before, 1e-12)
    # Z MUST shrink the most (WD target).
    assert rel_z_shrink > rel_y_shrink, (
        f"||Z|| must shrink MORE than ||Y|| when WD lands "
        f"on Z (Lemma 3.1): rel Z shrink={rel_z_shrink:.6f}, "
        f"rel Y shrink={rel_y_shrink:.6f}"
    )
    assert rel_z_shrink > rel_x_shrink, (
        f"||Z|| must shrink MORE than ||X|| when WD lands "
        f"on Z (Lemma 3.1): rel Z shrink={rel_z_shrink:.6f}, "
        f"rel X shrink={rel_x_shrink:.6f}"
    )
    # Z MUST have shrunk (WD term is positive).
    assert z_after < z_before, (
        f"||Z|| must decrease when WD > 0 "
        f"({z_before} -> {z_after})"
    )


@pytest.mark.unit
def test_sf_normuon_x_differs_from_z_after_real_step() -> None:
    """The averaged iterate ``X`` MUST differ from
    the fast iterate ``Z`` after MULTIPLE real steps
    with non-zero gradient (proves averaging is
    happening -- if X == Z the schedule-free triple
    collapsed).

    Single-step note: at ``t=1`` the averaging
    coefficient is ``c_1 = eta^2 / (1 * eta^2) = 1.0``
    by construction (the paper's ``X_{1} = Z_{1}``;
    the FIRST step is intentionally un-averaged so
    X starts at the gradient point). After step 2
    we have ``c_2 = 0.5`` and the average begins
    diverging from Z. The acceptance is that after
    a handful of steps ``X`` is a strict average
    of the Z iterates and NOT equal to the latest
    Z.
    """
    net = _TwoLayer()
    opt = SFNorMuonFactory().build(net, lr=0.01)
    # Drive a handful of forward+backward steps.
    for _ in range(5):
        x_in = torch.randn(2, 8)
        target = torch.randint(0, 4, (2,))
        logits = net(x_in)
        loss = nn.functional.cross_entropy(logits, target)
        loss.backward()
        opt.step()
    # X (averaged) and Z (fast) MUST differ for
    # each surviving weight parameter (the only
    # ``id(p)`` whose state was initialised -- the
    # post-warmup averaging is in effect).
    state_fc1 = opt.state[net.fc1.weight]
    state_fc2 = opt.state[net.fc2.weight]
    assert not torch.equal(state_fc1["x"], state_fc1["z"]), (
        "X (averaged) and Z (fast) must differ for "
        "fc1.weight after MULTIPLE real steps "
        "(averaging is the schedule-free invariant)"
    )
    assert not torch.equal(state_fc2["x"], state_fc2["z"]), (
        "X (averaged) and Z (fast) must differ for "
        "fc2.weight after MULTIPLE real steps"
    )


@pytest.mark.unit
def test_sf_normuon_averaging_coefficient_decreases_post_warmup() -> None:
    """Spec-fidelity regression (Phase 11d Stage 2 ARM A
    bug-fix acceptance): the averaging coefficient
    ``c_t = eta^2 / s_t`` MUST decrease toward 0 as
    ``t`` grows (with constant ``eta`` the closed form
    is ``1/t``). The previous (committed in 76204d9)
    implementation pinned ``c_t`` at 1.0 after warmup
    via ``min(1, t/warmup)`` -- that destroys the
    running-average semantics. The bug was invisible
    to the prior test surface because that surface
    ran fewer steps than warmup=2000.

    The acceptance: drive MANY MORE STEPS than
    ``warmup`` (set ``warmup=5``, run ``50`` steps),
    log ``c_t`` from the per-param state at every
    step via the optimizer's private buffer access,
    and assert (a) ``c_t`` is STRICTLY DECREASING
    after step 2 (no pin-at-1), (b) the limit ``c_t
    -> 0`` is approached (the last few ``c_t`` are
    an order of magnitude smaller than the first
    few), (c) ``X`` and ``Z`` DIVERGE post-warmup
    (the running-average is in effect: X is the
    average of all past Z iterates, NOT the latest
    Z -- if c were pinned at 1, X would equal Z).
    """
    net = _TwoLayer()
    # ``warmup=5`` is the explicit keyword in the
    # spec-fidelity regression: we want to PROVE the
    # averaging works BEYOND warmup. The acceptance
    # would FAIL on the old ``min(1, t/warmup)``
    # implementation only if we ran more steps than
    # warmup; the surface itself exercises the
    # post-warmup regime.
    opt = SFNorMuonFactory(warmup=5).build(
        net, lr=0.01, new_params={id(p) for p in net.parameters()},
    )
    # Drive 50 steps; collect ``c_t`` from the s/z
    # state of the surviving weight parameter. With
    # ``warmup=5`` the per-step computation is
    # ``c_t = (eta^2) / (s_t = sum_{i<=t} eta^2) =
    # 1/t`` (constant eta). The acceptance is
    # ``1/t`` strictly decreasing.
    c_history: list[float] = []
    xz_diff_history: list[float] = []
    for _ in range(50):
        x_in = torch.randn(2, 8)
        target = torch.randint(0, 4, (2,))
        logits = net(x_in)
        loss = nn.functional.cross_entropy(logits, target)
        loss.backward()
        opt.step()
        # Log c_t for the first surviving weight
        # parameter (``fc1.weight``). We reconstruct
        # ``c_t = eta^2 / s_t`` from the live ``s``
        # buffer (the post-step value -- the next
        # step's ``c``).
        s_val = float(opt.state[net.fc1.weight]["s"].item())
        eta = 0.01
        c_t = (eta * eta) / max(s_val, 1e-12)
        c_history.append(c_t)
        # Also log ``||X - Z||`` -- post-warmup this
        # MUST grow (X lags Z).
        x_t = opt.state[net.fc1.weight]["x"]
        z_t = opt.state[net.fc1.weight]["z"]
        xz_diff_history.append(
            float((x_t - z_t).abs().mean().item()),
        )
    # (a) c_t is strictly decreasing after step 2
    # (a single-step tolerance at step 1: the first
    # ``c_1 = 1.0``; after that the chain converges
    # to ``1/t``).
    for i in range(2, len(c_history)):
        assert c_history[i] < c_history[i - 1], (
            f"c_t must strictly decrease after step 2; "
            f"c_history={c_history[:5]}...{c_history[-5:]}"
        )
    # (b) c_t approaches 0 -- the last ``c_t`` is
    # an order of magnitude smaller than the first.
    assert c_history[-1] < c_history[2] / 10.0, (
        f"c_t must converge toward 0 (1/t); "
        f"c[-1]={c_history[-1]:.6f}, c[2]={c_history[2]:.6f}"
    )
    # (c) X diverges from Z post-warmup -- X is the
    # running average, Z is the latest iterate. The
    # first step has ``c_1 = 1`` so X = Z (allowed);
    # after step 2 the divergence should grow.
    assert xz_diff_history[-1] > xz_diff_history[1], (
        f"||X - Z|| must grow post-warmup; "
        f"first diff={xz_diff_history[1]:.6f}, "
        f"terminal diff={xz_diff_history[-1]:.6f}; "
        f"a flat or shrinking diff means X collapsed "
        f"to Z (averaging destroyed)"
    )


@pytest.mark.unit
def test_sf_normuon_lr_constant_across_steps() -> None:
    """The schedule-free property: ``lr`` is CONSTANT
    across steps (no decay schedule). The harness
    uses this to compare optimizers on equal LR --
    a "schedule-free" optimizer that decays its LR
    would defeat the comparison.

    We check ``optimizer.param_groups[i]['lr']``
    after multiple steps and verify it is unchanged.
    """
    net = _TwoLayer()
    opt = SFNorMuonFactory().build(net, lr=0.01)
    lr_before = float(opt.param_groups[0]["lr"])
    for _ in range(5):
        x_in = torch.randn(2, 8)
        target = torch.randint(0, 4, (2,))
        logits = net(x_in)
        loss = nn.functional.cross_entropy(logits, target)
        loss.backward()
        opt.step()
    lr_after = float(opt.param_groups[0]["lr"])
    assert lr_after == lr_before, (
        f"schedule-free invariant: lr must be constant "
        f"({lr_before} -> {lr_after}); a decaying lr "
        f"would defeat the schedule-free property"
    )