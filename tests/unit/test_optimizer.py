"""Optimizer param-group tests."""
from __future__ import annotations

import torch

from mind.model.mind_model import MindModel
from mind.training.optimizer import (
    build_optimizer,
    clamp_kerple_parameters,
    collect_kerple_parameters,
    regularize_kerple_parameters,
)


def _make_kerple_model() -> MindModel:
    torch.manual_seed(0)
    return MindModel(
        vocab_size=64,
        dim=16,
        n_layers=2,
        n_heads=2,
        head_dim=8,
        ffn_mult=2,
        max_seq_len=32,
        tied_embeddings=True,
        position_kind="kerple",
    )


def test_build_optimizer_keeps_kerple_logs_out_of_extra_param_group():
    model = _make_kerple_model()
    opt = build_optimizer(
        model,
        lr=1e-3,
        weight_decay=0.0,
        kerple_weight_decay=0.123,
    )
    assert len(opt.param_groups) == 2
    assert {g["weight_decay"] for g in opt.param_groups} == {0.0}


def test_clamp_kerple_parameters_bounds_log_params_only():
    model = _make_kerple_model()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".pos.log_p" in name or ".pos.log_r" in name:
                p.fill_(99.0)
    clamp_kerple_parameters(model, min_value=-2.0, max_value=2.0)
    for name, p in model.named_parameters():
        if ".pos.log_p" in name or ".pos.log_r" in name:
            detached = p.detach()
            assert float(detached.max()) <= 2.0
            assert float(detached.min()) >= -2.0


def test_regularize_kerple_parameters_applies_periodic_decay_and_clamp():
    model = _make_kerple_model()
    params = collect_kerple_parameters(model)
    with torch.no_grad():
        for p in params:
            p.fill_(1.0)
    regularize_kerple_parameters(
        params,
        lr=0.1,
        weight_decay=0.1,
        interval_steps=2,
        min_value=-2.0,
        max_value=2.0,
    )
    for p in params:
        assert torch.allclose(p.detach(), torch.full_like(p.detach(), 0.98))
