"""Checkpoint architecture restore tests."""
from __future__ import annotations

from pathlib import Path

import torch

from mind.model.mind_model import MindModel
from mind.mutations._shape import infer_block_shape
from mind.mutations.dispatcher import absorb, apply
from mind.training.checkpoint import preload_model, save_checkpoint
from mind.training.optimizer import build_optimizer


def _tiny_model() -> MindModel:
    return MindModel(
        vocab_size=64,
        dim=16,
        n_layers=3,
        n_heads=2,
        head_dim=8,
        ffn_mult=2,
        max_seq_len=32,
        tied_embeddings=True,
    )


def _commit(model: MindModel, action: str) -> None:
    wrapped = apply(model, action)
    wrapped.set_mask(1.0)
    absorb(model, wrapped, action)


def test_checkpoint_restores_evolved_block_and_cross_architecture(tmp_path: Path):
    torch.manual_seed(0)
    model = _tiny_model()
    _commit(model, "0.ffn.swiglu_to_geglu")
    _commit(model, "1.attention.softmax_to_sigmoid")
    _commit(model, "topology:2.none_to_single_skip")
    with torch.no_grad():
        model.cross_connections[2].gate_param.fill_(0.1)
    _commit(model, "width:0.ffn.h32_to_h160")
    _commit(model, "depth_add:after=1")

    opt = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, opt, None, step=7, extra={})

    fresh = _tiny_model()
    payload = preload_model(path, fresh, map_location="cpu")

    arch = payload["extra"]["model_architecture"]
    assert arch["kuark_summary"]["per_layer"][0]["ffn"] == "geglu"
    assert len(fresh.blocks) == 4
    assert len(fresh.cross_connections) == 4
    assert fresh.blocks[0].kuark_config["ffn"] == "geglu"
    assert fresh.blocks[1].kuark_config["attention"] == "sigmoid"
    assert fresh.cross_connections[3].kuark_kind == "single_skip"
    assert fresh.kuark_summary()["per_layer"][3]["cross_layer"] == "single_skip"
    assert infer_block_shape(fresh.blocks[0], fresh)["ffn_hidden"] == 160


def test_checkpoint_architecture_prevents_shape_compatible_ffn_amnesia(tmp_path: Path):
    model = _tiny_model()
    _commit(model, "0.ffn.swiglu_to_geglu")
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.0)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, opt, None, step=3, extra={})

    fresh = _tiny_model()
    assert fresh.blocks[0].kuark_config["ffn"] == "swiglu"
    preload_model(path, fresh, map_location="cpu")
    assert fresh.blocks[0].kuark_config["ffn"] == "geglu"
