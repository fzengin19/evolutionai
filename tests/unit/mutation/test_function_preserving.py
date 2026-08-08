"""FunctionPreservingInit tests (plan §3.4, §5.0 invariant #2).

The init must zero every ``nn.Linear`` weight and bias inside the
new module so the wrapped block computes ``block(x) = x`` at
insertion time. Any non-zero contribution at insertion time would
violate the byte-exact identity contract.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from evolutionai.core.types.records import InitContext
from evolutionai.model.block import Block
from evolutionai.model.registry import AxisRegistry
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.mutation.init.function_preserving import FunctionPreservingInit


def _new_block() -> MaskedBlock:
    reg = AxisRegistry.default()
    core = Block(
        dim=16,
        n_heads=2,
        head_dim=8,
        position="rope",
        attention="softmax",
        ffn="swiglu",
        norm="pre_rms",
        cross="none",
        registry=reg,
    )
    return MaskedBlock(base=core, new=core)



@pytest.mark.unit
def test_init_zeros_every_linear_weight() -> None:
    """Every ``nn.Linear`` weight and bias becomes exactly zero after init."""
    block = _new_block()
    FunctionPreservingInit().init(block, context=InitContext(target_idx=0, descriptor_kind='depth_add', extra=None))
    for module in block.modules():
        if isinstance(module, nn.Linear):
            assert torch.all(module.weight == 0).item(), (
                f"nn.Linear at {module!r} has non-zero weight after FunctionPreservingInit"
            )
            if module.bias is not None:
                assert torch.all(module.bias == 0).item()


@pytest.mark.unit
def test_init_makes_wrapped_block_byte_exact_identity() -> None:
    """``block(x) == x`` after FunctionPreservingInit (plan §5.0 invariant #2)."""
    block = _new_block()
    FunctionPreservingInit().init(block, context=InitContext(target_idx=0, descriptor_kind='depth_add', extra=None))
    block.eval()
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        out = block(x)
    assert torch.equal(out, x), (
        "FunctionPreservingInit did not produce a byte-exact identity block"
    )


@pytest.mark.unit
def test_init_raises_on_module_with_no_linear() -> None:
    """A module without any ``nn.Linear`` cannot be function-preserved."""
    empty = nn.Module()
    with pytest.raises(TypeError):
        FunctionPreservingInit().init(empty, context=InitContext(target_idx=0, descriptor_kind='depth_add', extra=None))
