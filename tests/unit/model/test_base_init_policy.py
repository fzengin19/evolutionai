"""Base init policy tests (base plan F0-2).

Locks the GPT-2 style fresh-base init: N(0, 0.02) on block Linears, zero
biases, and the 1/sqrt(2*n_layers) downscale on every residual-writing
projection -- resolved through an explicit per-axis-kind inventory so a
new axis cannot silently escape. Also locks that the policy is NOT part
of ModelBuilder.build / record.rebuild (growth-dock and restore paths
must stay byte-exact).
"""

from __future__ import annotations

import inspect
import math

import pytest
import torch
import torch.nn as nn

from evolutionai.config.growth import genesis_hybrid_block_specs
from evolutionai.core.types.kuark import KuarkConfig
from evolutionai.model import record as record_module
from evolutionai.model.block import Block
from evolutionai.model.builder import ModelBuilder
from evolutionai.model.init_policy import (
    INIT_STD,
    apply_base_init,
    residual_writer_names,
)
from evolutionai.model.record import capture, rebuild
from evolutionai.model.registry import AxisRegistry

N_LAYERS = 6


def _cfg() -> KuarkConfig:
    return KuarkConfig(
        n_layers=N_LAYERS,
        dim=128,
        n_heads=2,
        head_dim=64,
        vocab_size=256,
        max_seq_len=512,
        qk_norm=True,
    )


def _hybrid_net():
    return ModelBuilder().build(_cfg(), block_specs=genesis_hybrid_block_specs(N_LAYERS))


@pytest.mark.unit
def test_block_linears_get_std_002_and_zero_bias() -> None:
    """Every attention/ffn Linear is N(0, 0.02) after the policy (writers aside)."""
    net = _hybrid_net()
    apply_base_init(net, N_LAYERS)
    checked = 0
    for block in (m for m in net.modules() if isinstance(m, Block)):
        writers = set(residual_writer_names(block))
        for axis_name in ("attention", "ffn"):
            axis = getattr(block, axis_name)
            for name, mod in axis.named_modules(prefix=axis_name):
                if not isinstance(mod, nn.Linear) or name in writers:
                    continue
                std = mod.weight.std().item()
                assert abs(std - INIT_STD) < 0.2 * INIT_STD, (name, std)
                if mod.bias is not None:
                    assert mod.bias.abs().max().item() == 0.0
                checked += 1
    assert checked > 0


@pytest.mark.unit
def test_every_residual_writer_downscaled_per_axis_kind() -> None:
    """Inventory walk: out / out_proj / w3 all carry the 1/sqrt(2N) downscale.

    The hybrid base covers softmax+sparse (out), mamba2 (out_proj) and
    swiglu (w3) in one net, so one walk exercises three writer kinds.
    """
    net = _hybrid_net()
    apply_base_init(net, N_LAYERS)
    expected_std = INIT_STD / math.sqrt(2.0 * N_LAYERS)
    kinds_seen: set[str] = set()
    for block in (m for m in net.modules() if isinstance(m, Block)):
        for name in residual_writer_names(block):
            writer = block.get_submodule(name)
            std = writer.weight.std().item()
            assert abs(std - expected_std) < 0.25 * expected_std, (name, std)
            kinds_seen.add(name)
    assert {"attention.out", "attention.out_proj", "ffn.w3"} <= kinds_seen


@pytest.mark.unit
def test_unclassified_axis_kind_raises() -> None:
    """A new axis kind missing from the inventory must fail loudly, not skip."""
    net = _hybrid_net()
    first_block = next(m for m in net.modules() if isinstance(m, Block))

    class _RogueAxis(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mystery = nn.Linear(8, 8)

    first_block.attention = _RogueAxis()
    with pytest.raises(ValueError, match="unclassified attention axis"):
        apply_base_init(net, N_LAYERS)


@pytest.mark.unit
def test_policy_is_not_in_build_or_rebuild_paths() -> None:
    """apply_base_init stays OUT of ModelBuilder.build and record.rebuild.

    The growth/dock and snapshot-restore paths rebuild modules from records;
    if the policy ever leaks in there, function-preserving identity inits
    stop being byte-exact. Source inspection is the regression lock; the
    behavioral check asserts a rebuilt clone strict-loads the trained
    tensors unchanged.
    """
    assert "apply_base_init" not in inspect.getsource(ModelBuilder.build)
    assert "apply_base_init" not in inspect.getsource(record_module)
    net = _hybrid_net()
    apply_base_init(net, N_LAYERS)
    clone = rebuild(capture(net), AxisRegistry.default())
    clone.load_state_dict(net.state_dict())
    for (k1, a), (k2, b) in zip(
        net.state_dict().items(), clone.state_dict().items()
    ):
        assert k1 == k2 and torch.equal(a, b)


@pytest.mark.unit
def test_identity_contracts_untouched() -> None:
    """Cross axes keep their identity init: the policy never walks them."""
    net = _hybrid_net()
    hyper = [
        m for m in net.modules()
        if type(m).__name__ == "HyperCross"
    ]
    assert hyper, "genesis pattern must include hyper crosses on the deep tail"
    apply_base_init(net, N_LAYERS)
    for h in hyper:
        assert h.proj.weight.abs().max().item() == 0.0
        assert torch.equal(
            h.proj.bias,
            torch.cat([torch.ones(h.dim), torch.zeros(h.dim)]),
        )


@pytest.mark.unit
def test_fresh_base_activation_variance_bounded_on_gpu() -> None:
    """GPU real-flow: depth-wise hidden-state scale stays bounded after init."""
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for real-flow activation check")
    device = torch.device("cuda")
    torch.manual_seed(0)
    net = _hybrid_net().to(device)
    apply_base_init(net, N_LAYERS)
    tokens = torch.randint(0, 256, (2, 256), device=device)
    stds: list[float] = []

    def _hook(_mod, _inp, out):
        stds.append(out.float().std().item())

    handles = [blk.register_forward_hook(_hook) for blk in net.blocks]
    try:
        logits = net(tokens)
    finally:
        for h in handles:
            h.remove()
    assert torch.isfinite(logits).all()
    assert len(stds) == N_LAYERS
    # With the 1/sqrt(2N) downscale the residual stream grows gently; a
    # blow-up (the kaiming-default failure mode) shows up as an order-of-
    # magnitude jump across the stack.
    assert max(stds) / min(stds) < 8.0, stds
