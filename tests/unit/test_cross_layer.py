"""Cross-layer module and MaskedCross tests."""
from __future__ import annotations

import pytest
import torch

from mind.model.cross_layer import (
    CROSS_LAYER_OPTIONS,
    HyperConnection,
    MultiSkip,
    NoCrossConnection,
    SingleSkip,
    build_cross_connection,
)
from mind.model.masked_cross import MaskedCross


def _gate_param_for(target: float) -> float:
    return float(torch.logit(torch.tensor((target + 1.0) * 0.5)))


# ---------------------------------------------------------------------------
# Variants — fresh init must be function-preserving (out == x)
# ---------------------------------------------------------------------------


def test_no_cross_connection_is_pass_through():
    cc = NoCrossConnection()
    x = torch.randn(2, 5, 8)
    prior = [torch.randn(2, 5, 8) for _ in range(3)]
    out = cc(x, prior)
    assert torch.equal(out, x)


def test_no_cross_connection_zero_params():
    cc = NoCrossConnection()
    assert sum(p.numel() for p in cc.parameters()) == 0


def test_single_skip_zero_init_is_identity():
    """gate_param=0 at init → out = x byte-exact even with prior present."""
    cc = SingleSkip(dim=8, skip_depth=2)
    x = torch.randn(2, 5, 8)
    prior = [torch.randn(2, 5, 8) for _ in range(3)]
    out = cc(x, prior)
    assert torch.equal(out, x)


def test_single_skip_with_short_prior_returns_x():
    """If prior is shorter than skip_depth, the connection collapses to identity."""
    cc = SingleSkip(dim=8, skip_depth=3)
    x = torch.randn(2, 5, 8)
    out = cc(x, prior=[torch.randn(2, 5, 8)])  # only 1 prior, need 3
    assert torch.equal(out, x)


def test_single_skip_after_alpha_warm_changes_output():
    """skip_depth=2 means `prior[-2]` is used (i.e. 2 layers back)."""
    cc = SingleSkip(dim=4, skip_depth=2)
    with torch.no_grad():
        cc.gate_param.fill_(_gate_param_for(0.5))
    x = torch.zeros(1, 1, 4)
    skip_tensor = torch.ones(1, 1, 4)
    prior = [skip_tensor, torch.zeros(1, 1, 4)]  # prior[-2] is skip_tensor
    out = cc(x, prior)
    assert torch.allclose(out, 0.5 * skip_tensor)


def test_multi_skip_zero_init_is_identity():
    cc = MultiSkip(dim=8, depths=(1, 2, 3))
    x = torch.randn(2, 5, 8)
    prior = [torch.randn(2, 5, 8) for _ in range(4)]
    out = cc(x, prior)
    assert torch.equal(out, x)


def test_multi_skip_partial_prior_uses_available():
    cc = MultiSkip(dim=4, depths=(1, 2, 3))
    with torch.no_grad():
        cc.gate_params.fill_(0.0)
    # No gates active → identity even with partial prior.
    out = cc(torch.zeros(1, 1, 4), prior=[torch.ones(1, 1, 4)])
    assert torch.allclose(out, torch.zeros(1, 1, 4))


def test_hyper_connection_zero_init_is_identity():
    cc = HyperConnection(dim=8, k=3)
    x = torch.randn(2, 5, 8)
    prior = [torch.randn(2, 5, 8) for _ in range(5)]
    out = cc(x, prior)
    assert torch.equal(out, x)


def test_hyper_connection_empty_prior_returns_x():
    cc = HyperConnection(dim=8, k=3)
    x = torch.randn(2, 5, 8)
    out = cc(x, prior=[])
    assert torch.equal(out, x)


def test_variant_kuark_kind_strings():
    assert NoCrossConnection().kuark_kind == "none"
    assert SingleSkip(dim=8).kuark_kind == "single_skip"
    assert MultiSkip(dim=8).kuark_kind == "multi_skip"
    assert HyperConnection(dim=8).kuark_kind == "hyper"


# ---------------------------------------------------------------------------
# Builder + registry
# ---------------------------------------------------------------------------


def test_build_each_registered_option_succeeds():
    for opt in CROSS_LAYER_OPTIONS:
        cc = build_cross_connection(opt, dim=8) if opt != "none" else build_cross_connection(opt)
        assert cc.kuark_kind == opt


def test_build_unknown_option_raises():
    with pytest.raises(ValueError):
        build_cross_connection("not_a_kind")


def test_cross_layer_options_includes_all_four():
    assert set(CROSS_LAYER_OPTIONS) == {"none", "single_skip", "multi_skip", "hyper"}


# ---------------------------------------------------------------------------
# MaskedCross — MSG zırhı contract
# ---------------------------------------------------------------------------


def test_masked_cross_default_mask_zero_returns_base():
    base = NoCrossConnection()
    new = SingleSkip(dim=8)
    with torch.no_grad():
        new.gate_param.fill_(_gate_param_for(0.8))  # force non-identity if mask were not 0
    mc = MaskedCross(base, new)
    x = torch.randn(1, 4, 8)
    prior = [torch.ones(1, 4, 8), torch.ones(1, 4, 8)]
    out = mc(x, prior)
    assert torch.equal(out, x)   # base path = NoCross → x


def test_masked_cross_full_mask_returns_new():
    base = NoCrossConnection()
    new = SingleSkip(dim=4, skip_depth=1)
    with torch.no_grad():
        new.gate_param.fill_(_gate_param_for(0.5))
    mc = MaskedCross(base, new)
    mc.set_mask(1.0)
    x = torch.zeros(1, 1, 4)
    prior = [torch.ones(1, 1, 4)]
    out = mc(x, prior)
    assert torch.allclose(out, 0.5 * torch.ones(1, 1, 4))


def test_masked_cross_step_mask_hits_one_in_finite_steps():
    mc = MaskedCross(NoCrossConnection(), SingleSkip(dim=8))
    for _ in range(10):
        mc.step_mask(ramp_steps=10)
    assert float(mc.mask.item()) == 1.0


def test_masked_cross_set_mask_clamps():
    mc = MaskedCross(NoCrossConnection(), SingleSkip(dim=8))
    mc.set_mask(2.0)
    assert float(mc.mask.item()) == 1.0
    mc.set_mask(-0.5)
    assert float(mc.mask.item()) == 0.0


def test_masked_cross_kuark_kind_reflects_new():
    mc = MaskedCross(NoCrossConnection(), HyperConnection(dim=8))
    assert mc.kuark_kind == "hyper"
