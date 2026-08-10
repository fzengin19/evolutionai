"""SFNorMuon.state_metrics() / param_diagnostics() tests (base plan F0-5).

No separate EMA shadow exists (sf_normuon's ``x`` IS the running
average); the saturation rule reads ``||x - z|| / ||x||`` through this
API on the telemetry cadence. The metrics must be finite, zero before
any state exists, and computed with one aggregated host sync.

``param_diagnostics()`` is the per-parameter counterpart added for the
Faz 6 gate telemetry: ``state_metrics()`` is a global aggregate and
cannot answer "has THIS gate parameter ever been stepped".
"""

from __future__ import annotations

import math

import pytest
import torch

from evolutionai.training.optimizer.sf_normuon import SFNorMuonFactory


def _require_gpu() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for optimizer state metrics")
    return torch.device("cuda")


def _build(device: torch.device):
    net = torch.nn.Sequential(
        torch.nn.Linear(32, 32, bias=False), torch.nn.Linear(32, 8, bias=True),
    ).to(device)
    opt = SFNorMuonFactory().build(net, lr=0.02, new_params=None, weight_decay=0.0)
    return net, opt


def _step(net, opt, device) -> None:
    opt.zero_grad(set_to_none=True)
    opt.eval_point()
    out = net(torch.randn(4, 32, device=device))
    out.pow(2).mean().backward()
    opt.step()
    opt.train_point()


@pytest.mark.unit
def test_metrics_before_any_step_are_zero() -> None:
    device = _require_gpu()
    _, opt = _build(device)
    m = opt.state_metrics()
    # warmup=0 (default factory) -> current_lr is the constant eta even
    # before the first step; the distances are still zero.
    assert m == {
        "xz_rel_dist": 0.0, "x_norm": 0.0, "params_tracked": 0.0,
        "current_lr": pytest.approx(0.02),
    }


@pytest.mark.unit
def test_current_lr_ramps_with_warmup() -> None:
    device = _require_gpu()
    torch.manual_seed(3)
    net = torch.nn.Sequential(
        torch.nn.Linear(32, 32, bias=False), torch.nn.Linear(32, 8, bias=True),
    ).to(device)
    # warmup=4 -> eta_t = 0.02 * min(1, t/4): ramps over the first 4 steps.
    opt = SFNorMuonFactory(warmup=4).build(
        net, lr=0.02, new_params=None, weight_decay=0.0,
    )
    seen: list[float] = []
    for _ in range(6):
        _step(net, opt, device)
        seen.append(opt.state_metrics()["current_lr"])
    # t=1..4 ramp (0.005, 0.010, 0.015, 0.020) then clamp flat at 0.020.
    assert seen[0] == pytest.approx(0.005)
    assert seen[3] == pytest.approx(0.020)
    assert seen[4] == pytest.approx(0.020)
    assert seen == sorted(seen)  # monotone non-decreasing


@pytest.mark.unit
def test_metrics_keys_finite_and_x_equals_z_at_t1() -> None:
    device = _require_gpu()
    torch.manual_seed(0)
    net, opt = _build(device)
    _step(net, opt, device)
    m = opt.state_metrics()
    assert set(m) == {"xz_rel_dist", "x_norm", "params_tracked", "current_lr"}
    assert all(
        isinstance(v, float) and torch.isfinite(torch.tensor(v)) for v in m.values()
    )
    # c_1 = 1/1: X collapses onto Z after the first step, so the
    # relative distance starts at (numerically) zero.
    assert m["xz_rel_dist"] < 1e-6
    assert m["x_norm"] > 0.0
    assert m["params_tracked"] == 3.0  # two weights + one bias


@pytest.mark.unit
def test_distance_grows_once_z_outruns_the_average() -> None:
    device = _require_gpu()
    torch.manual_seed(1)
    net, opt = _build(device)
    for _ in range(5):
        _step(net, opt, device)
    m = opt.state_metrics()
    assert m["xz_rel_dist"] > 0.0
    assert m["params_tracked"] == 3.0


@pytest.mark.unit
def test_single_host_sync_per_call() -> None:
    """The aggregation syncs the device ONCE regardless of param count."""
    device = _require_gpu()
    torch.manual_seed(2)
    net, opt = _build(device)
    _step(net, opt, device)

    calls = {"n": 0}
    original_tolist = torch.Tensor.tolist
    original_item = torch.Tensor.item

    def _counting_tolist(self):
        calls["n"] += 1
        return original_tolist(self)

    def _counting_item(self):
        calls["n"] += 1
        return original_item(self)

    try:
        torch.Tensor.tolist = _counting_tolist
        torch.Tensor.item = _counting_item
        opt.state_metrics()
    finally:
        torch.Tensor.tolist = original_tolist
        torch.Tensor.item = original_item
    assert calls["n"] == 1, calls["n"]


# ---------------------------------------------------------------------------
# param_diagnostics(): the per-parameter read behind the gate telemetry.
# ---------------------------------------------------------------------------
class _GateNet(torch.nn.Module):
    """A 1-D gate parameter shaped exactly like a docked Lego's mask."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(32, 8, bias=False)
        self.gate = torch.nn.Parameter(
            torch.full((1,), 1e-4, dtype=torch.float32)
        )

    def forward(self, x):  # noqa: D102 -- test fixture
        return self.linear(x) * self.gate


def _gate_step(net: _GateNet, opt, device: torch.device) -> None:
    opt.zero_grad(set_to_none=True)
    opt.eval_point()
    net(torch.randn(4, 32, device=device)).pow(2).mean().backward()
    opt.step()
    opt.train_point()


@pytest.mark.unit
def test_param_diagnostics_before_any_step_reports_step_zero() -> None:
    """A tracked-but-unstepped parameter has no moments yet.

    ``eval_point()`` touches ``self.state[p]`` (a defaultdict) and so
    materialises an EMPTY entry before the first ``step()``; the reported
    snapshot must be the untouched one either way.
    """
    device = _require_gpu()
    net = _GateNet().to(device)
    opt = SFNorMuonFactory().build(net, lr=0.02, new_params=None, weight_decay=0.0)
    fresh = opt.param_diagnostics(net.gate)
    assert fresh == {
        "step": 0, "m_norm": None, "v_norm": None, "x_norm": None,
        "z_norm": None,
    }
    # Whatever the real pre-step state is, the answer does not change.
    opt.eval_point()
    assert opt.param_diagnostics(net.gate) == fresh


@pytest.mark.unit
def test_param_diagnostics_on_untracked_parameter_does_not_raise() -> None:
    """The gate can legitimately be inspected before it joins an optimizer.

    ``state_metrics()["params_tracked"]`` only counts parameters with an
    ``x``/``z`` entry, which sf_normuon only materialises on their FIRST
    real ``step()`` (see ``test_metrics_before_any_step_are_zero``) --
    stepping ``net``'s own two parameters here establishes that non-zero
    baseline, so the assertion below actually proves the untracked probe
    added nothing, rather than trivially matching an unstepped 0.0.
    """
    device = _require_gpu()
    net = _GateNet().to(device)
    opt = SFNorMuonFactory().build(net, lr=0.02, new_params=None, weight_decay=0.0)
    _gate_step(net, opt, device)
    stranger = torch.nn.Parameter(torch.ones(1, device=device))
    assert opt.param_diagnostics(stranger) == {
        "step": 0, "m_norm": None, "v_norm": None, "x_norm": None,
        "z_norm": None,
    }
    # Reading an untracked parameter must not register it either.
    assert stranger not in opt.state
    assert opt.state_metrics()["params_tracked"] == 2.0


@pytest.mark.unit
def test_param_diagnostics_counts_steps_and_reports_finite_norms() -> None:
    """After N real steps the gate's own entry proves it was updated."""
    device = _require_gpu()
    torch.manual_seed(7)
    net = _GateNet().to(device)
    opt = SFNorMuonFactory().build(net, lr=0.02, new_params=None, weight_decay=0.0)
    for _ in range(4):
        _gate_step(net, opt, device)
    diagnostics = opt.param_diagnostics(net.gate)
    assert diagnostics["step"] == 4
    for key in ("m_norm", "v_norm", "x_norm", "z_norm"):
        value = diagnostics[key]
        assert isinstance(value, float), key
        assert math.isfinite(value), (key, value)
        assert value > 0.0, (key, value)


@pytest.mark.unit
def test_param_diagnostics_does_not_perturb_state_metrics() -> None:
    """The per-parameter read is observation-only (regression guard)."""
    device = _require_gpu()
    torch.manual_seed(8)
    net = _GateNet().to(device)
    opt = SFNorMuonFactory().build(net, lr=0.02, new_params=None, weight_decay=0.0)
    for _ in range(3):
        _gate_step(net, opt, device)
    before = opt.state_metrics()
    opt.param_diagnostics(net.gate)
    opt.param_diagnostics(net.linear.weight)
    assert opt.state_metrics() == before

