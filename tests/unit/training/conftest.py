from __future__ import annotations

from importlib import import_module
from typing import Any

import pytest
from evolutionai.config.model import ModelConfig
from evolutionai.model.builder import ModelBuilder
from evolutionai.model.network import MindNetwork


def _try_import(module_path: str, attr: str) -> Any:
    try:
        module = import_module(module_path)
        return getattr(module, attr)
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"{module_path}.{attr} not yet implemented: {exc}")


@pytest.fixture
def adamw_factory_cls() -> Any:
    return _try_import("evolutionai.training.optimizer.adamw", "AdamWFactory")


@pytest.fixture
def normuon_factory_cls() -> Any:
    return _try_import("evolutionai.training.optimizer.normuon", "NormuonFactory")


@pytest.fixture
def optimizer_dispatch_cls() -> Any:
    return _try_import("evolutionai.training.optimizer.factory", "OptimizerKindDispatch")


@pytest.fixture
def copy_momentum_transfer_cls() -> Any:
    return _try_import("evolutionai.training.optimizer.state_transfer", "CopyMomentumTransfer")


@pytest.fixture
def zero_warmup_transfer_cls() -> Any:
    return _try_import(
        "evolutionai.mutation.integration._state_transfer", "ZeroWarmupTransfer"
    )


@pytest.fixture
def sky_ladder_cls() -> Any:
    return _try_import("evolutionai.training.schedule.skyladder", "SkyLadder")


@pytest.fixture
def wsd_cls() -> Any:
    return _try_import("evolutionai.training.schedule.wsd", "Wsd")


@pytest.fixture
def schedule_dispatch_cls() -> Any:
    return _try_import("evolutionai.training.schedule", "ScheduleKindDispatch")


@pytest.fixture
def cold_network() -> MindNetwork:
    config = ModelConfig(
        dim=16,
        n_heads=2,
        head_dim=8,
        n_layers=2,
        vocab_size=32,
        max_seq_len=16,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        factorized_emb_rank=0,
    )
    return ModelBuilder().build(config)
