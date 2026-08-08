"""AxisRegistry unit tests (plan §3.8 ABC registration pattern, §6 Faz 2)."""

from __future__ import annotations

import pytest
from evolutionai.core.interfaces.axes import PositionEncoding
from evolutionai.model.registry import AxisRegistry


@pytest.mark.unit
def test_registry_registers_eager_position_impls() -> None:
    reg = AxisRegistry.position()
    assert reg.has("rope")
    assert reg.has("nope")
    assert reg.has("kerple")
    assert reg.has("latent")


@pytest.mark.unit
def test_registry_registers_eager_attention_impls() -> None:
    reg = AxisRegistry.attention()
    assert reg.has("softmax")
    assert reg.has("relu2")
    assert reg.has("differential")
    assert reg.has("sigmoid")
    assert reg.has("sparse")
    assert reg.has("mamba")


@pytest.mark.unit
def test_registry_registers_eager_ffn_impls() -> None:
    reg = AxisRegistry.ffn()
    assert reg.has("swiglu")
    assert reg.has("geglu")
    assert reg.has("vanilla")
    assert reg.has("relu2_ffn")


@pytest.mark.unit
def test_registry_registers_eager_norm_impls() -> None:
    reg = AxisRegistry.norm()
    assert reg.has("pre_rms")
    assert reg.has("post_rms")
    assert reg.has("sandwich")
    assert reg.has("deep")


@pytest.mark.unit
def test_registry_registers_eager_cross_impls() -> None:
    reg = AxisRegistry.cross()
    assert reg.has("none")
    assert reg.has("single_skip")
    assert reg.has("multi_skip")
    assert reg.has("hyper")


@pytest.mark.unit
def test_registry_unknown_kind_raises() -> None:
    reg = AxisRegistry.position()
    with pytest.raises(Exception):
        reg.build("nonexistent_kind", dim=64, n_heads=4, head_dim=16)


@pytest.mark.unit
def test_registry_build_returns_abc_subclass() -> None:
    reg = AxisRegistry.position()
    instance = reg.build("rope", dim=64, n_heads=4, head_dim=16)
    assert isinstance(instance, PositionEncoding)
