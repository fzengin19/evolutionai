"""register_new_params must preserve the SF-NorMuon 2D/1D grouping contract.

A grown block's 1-D params (norms / gains / biases) must NOT receive weight decay:
the initial ``_sf_param_groups`` split puts them in a ``weight_decay=0.0`` group, and
the grow-time registration path has to keep that invariant. Before the fix all new
params were dumped into one group with no ``weight_decay`` key, so 1-D params
inherited the optimizer default (0.05) and were pulled toward zero.
"""
from __future__ import annotations

import torch
from torch.nn import Parameter

from evolutionai.mutation.integration._helpers import register_new_params
from evolutionai.training.optimizer.sf_normuon import _SFNorMuonImpl


def _group_of(optimizer, param):
    for g in optimizer.param_groups:
        if any(p is param for p in g["params"]):
            return g
    raise AssertionError("param not found in any group")


def _fresh_optimizer(default_wd: float = 0.05) -> _SFNorMuonImpl:
    seed = Parameter(torch.randn(4, 4))
    return _SFNorMuonImpl([seed], lr=0.01, weight_decay=default_wd)


def test_1d_params_get_zero_weight_decay_2d_keep_default():
    opt = _fresh_optimizer(default_wd=0.05)
    new_2d = Parameter(torch.randn(3, 3))
    new_1d = Parameter(torch.zeros(3))   # a norm gain / bias

    register_new_params(opt, [new_2d, new_1d], lr=0.02)

    g2d = _group_of(opt, new_2d)
    g1d = _group_of(opt, new_1d)
    # 1-D param: its own group, weight_decay exactly 0.0 (the contract).
    assert g1d["weight_decay"] == 0.0
    assert g1d is not g2d
    # 2-D param: inherits the optimizer default weight_decay (unchanged behaviour).
    assert g2d["weight_decay"] == 0.05
    # Both carry the requested lr.
    assert g1d["lr"] == 0.02 and g2d["lr"] == 0.02


def test_only_2d_adds_single_group_no_zero_wd_group():
    opt = _fresh_optimizer()
    before = len(opt.param_groups)
    a, b = Parameter(torch.randn(2, 5)), Parameter(torch.randn(5, 2))
    register_new_params(opt, [a, b], lr=0.03)
    assert len(opt.param_groups) == before + 1
    assert _group_of(opt, a)["weight_decay"] == 0.05


def test_only_1d_adds_single_zero_wd_group():
    opt = _fresh_optimizer()
    before = len(opt.param_groups)
    n1, n2 = Parameter(torch.ones(4)), Parameter(torch.zeros(6))
    register_new_params(opt, [n1, n2], lr=0.03)
    assert len(opt.param_groups) == before + 1
    assert _group_of(opt, n1)["weight_decay"] == 0.0


def test_non_optimizer_and_empty_are_noops():
    # Not a real optimizer -> silent no-op (no raise).
    register_new_params(object(), [Parameter(torch.randn(2, 2))], lr=0.01)
    # No real params -> no group added.
    opt = _fresh_optimizer()
    before = len(opt.param_groups)
    register_new_params(opt, [], lr=0.01)
    assert len(opt.param_groups) == before
