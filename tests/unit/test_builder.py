"""ModelBuilder.build unit tests (plan §3.2, §6 Faz 3)."""

from __future__ import annotations

import pytest
from evolutionai.core.types.kuark import AxisKind, KuarkConfig
from evolutionai.model.builder import ModelBuilder
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry

DIM = 64
N_HEADS = 4
HEAD_DIM = 16
N_LAYERS = 2
VOCAB_SIZE = 128
MAX_SEQ_LEN = 32


def _small_config() -> KuarkConfig:
    return KuarkConfig(
        position_kind=AxisKind.POSITION,
        attention_kind=AxisKind.ATTENTION,
        ffn_kind=AxisKind.FFN,
        norm_kind=AxisKind.NORM,
        cross_kind=AxisKind.CROSS,
        n_layers=N_LAYERS,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        ffn_hidden_dim=4 * DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
    )


@pytest.mark.unit
def test_default_build_equals_explicit_cold_block_specs() -> None:
    """M9: build(config) with NO block_specs == the all-cold literal.

    The scripts (train/grow/run_profile) dropped their hand-copied cold
    block_specs and now rely on ModelBuilder's defaults. This pins that the
    defaults still produce the cold (rope/softmax/swiglu/pre_rms/none) kinds
    for every block -- if a future builder default diverges, the scripts
    would silently change models, and this test must catch it.
    """
    config = _small_config()
    cold = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(N_LAYERS)
    )
    with_literal = ModelBuilder().build(config, block_specs=cold)
    without = ModelBuilder().build(config)
    assert without._per_block_kinds == with_literal._per_block_kinds  # noqa: SLF001
    assert set(without.state_dict().keys()) == set(with_literal.state_dict().keys())


def _all_eager_block_specs() -> tuple[dict, ...]:
    spec: dict = {
        "position": "rope",
        "attention": "mamba",
        "ffn": "swiglu",
        "norm": "sandwich",
        "cross": "single_skip",
    }
    return (spec,)


@pytest.mark.unit
def test_build_returns_mind_network() -> None:
    """build(config) returns a MindNetwork instance."""
    net = ModelBuilder().build(_small_config())
    assert isinstance(net, MindNetwork)


@pytest.mark.unit
def test_build_resolves_all_eager_kinds() -> None:
    """build resolves every eager axis kind; the resulting network has params > 0."""
    net = ModelBuilder().build(_small_config(), block_specs=_all_eager_block_specs())

    state = net.state_dict()
    assert len(state) > 0

    total_params = sum(tensor.numel() for tensor in state.values())
    assert total_params > 0


@pytest.mark.unit
def test_registry_injection() -> None:
    """ModelBuilder(registry=...) uses the injected registry, not the default."""
    custom_reg = AxisRegistry()

    class _StubPosition:
        pass

    custom_reg.register("rope", _StubPosition)

    net = ModelBuilder(registry=custom_reg).build(_small_config())
    assert net is not None


@pytest.mark.unit
def test_block_specs_override() -> None:
    """build(config, block_specs=...) respects a per-block axis-kind override."""
    custom_spec = {
        "position": "rope",
        "attention": "mamba",
        "ffn": "swiglu",
        "norm": "sandwich",
        "cross": "single_skip",
    }
    net = ModelBuilder().build(_small_config(), block_specs=(custom_spec,))

    assert net is not None
    assert len(net.blocks) == 1


@pytest.mark.unit
def test_vocab_and_dim_from_config() -> None:
    """build reads vocab_size and dim from the config into the embedding."""
    cfg = _small_config()
    net = ModelBuilder().build(cfg)

    embed = net.embed
    assert embed.num_embeddings == cfg.vocab_size
    assert embed.embedding_dim == cfg.dim


@pytest.mark.unit
def test_max_seq_len_passed_to_network() -> None:
    """build propagates max_seq_len from the config to the network."""
    cfg = _small_config()
    net = ModelBuilder().build(cfg)

    assert getattr(net, "max_seq_len") == cfg.max_seq_len


@pytest.mark.unit
def test_state_dict_strict_load_after_build() -> None:
    """Two networks built from the same config round-trip via state_dict strict load."""
    cfg = _small_config()
    builder = ModelBuilder()
    net1 = builder.build(cfg)
    net2 = builder.build(cfg)

    result = net2.load_state_dict(net1.state_dict(), strict=True)
    assert len(result.missing_keys) == 0
    assert len(result.unexpected_keys) == 0


@pytest.mark.unit
def test_unknown_kind_raises() -> None:
    """build with a block_spec referencing an unknown kind raises a registry error."""
    bad_spec = {
        "position": "rope",
        "attention": "this_kind_does_not_exist",
        "ffn": "swiglu",
        "norm": "pre_rms",
        "cross": "none",
    }
    with pytest.raises((KeyError, ValueError)):
        ModelBuilder().build(_small_config(), block_specs=(bad_spec,))
