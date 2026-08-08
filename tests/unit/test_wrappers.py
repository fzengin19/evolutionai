"""Mask wrapper unit tests (plan §3.8 mask=0 byte-exact base, §6 Faz 2)."""

from __future__ import annotations

import pytest
import torch
from evolutionai.model.wrappers import IdentityBlock, MaskedBlock, MaskedCross
from torch import Tensor

DIM = 64
BATCH = 2
SEQ_LEN = 8


@pytest.fixture
def x_tensor() -> Tensor:
    return torch.randn(BATCH, SEQ_LEN, DIM)


@pytest.mark.unit
def test_identity_block_is_function_passthrough(x_tensor: Tensor) -> None:
    """IdentityBlock.forward(x) == x."""
    block = IdentityBlock(dim=DIM)
    out = block(x_tensor)
    assert torch.equal(out, x_tensor)


@pytest.mark.unit
def test_masked_block_zero_mask_byte_exact(x_tensor: Tensor) -> None:
    """MaskedBlock with mask=0 returns the same output as the unmasked base."""
    from evolutionai.model.block import Block

    base = Block(
        dim=DIM,
        n_heads=4,
        head_dim=16,
        position="rope",
        attention="softmax",
        ffn="swiglu",
        norm="pre_rms",
        cross="none",
    )
    # MSG: base=new=identity-mask-0 sample (function-preserving).
    masked = MaskedBlock(base=base, new=base)
    masked.set_mask(0.0)
    out_masked = masked(x_tensor)
    out_base = base(x_tensor)
    assert torch.allclose(out_masked, out_base, atol=1e-6)


@pytest.mark.unit
def test_masked_cross_zero_mask_byte_exact(x_tensor: Tensor) -> None:
    """MaskedCross with mask=0 returns base identity output."""
    from evolutionai.model.registry import AxisRegistry

    base = AxisRegistry.cross().build("single_skip", dim=DIM)
    masked = MaskedCross(base=base, new=base)
    masked.set_mask(0.0)
    priors = [torch.randn(BATCH, SEQ_LEN, DIM) for _ in range(3)]
    out_masked = masked(x_tensor, priors)
    out_base = base(x_tensor, priors)
    assert torch.allclose(out_masked, out_base, atol=1e-6)


@pytest.mark.unit
def test_masked_block_gates_branch_calls_by_mask(x_tensor: Tensor) -> None:
    """Stage-1 compute contract: mask==0 runs ONLY base, mask==1 runs ONLY new,
    0<mask<1 runs BOTH. The dormant branch's forward must be SKIPPED at a
    committed mask (real ``forward_pre_hook`` counters on two DISTINCT real
    Blocks -- no mocks; this is what halves the committed-stack compute).
    """
    from evolutionai.model.block import Block

    def _block() -> Block:
        return Block(
            dim=DIM, n_heads=4, head_dim=16, position="rope",
            attention="softmax", ffn="swiglu", norm="pre_rms", cross="none",
        )

    base, new = _block(), _block()
    masked = MaskedBlock(base=base, new=new)

    counts = {"base": 0, "new": 0}
    base.register_forward_pre_hook(
        lambda m, i: counts.__setitem__("base", counts["base"] + 1)
    )
    new.register_forward_pre_hook(
        lambda m, i: counts.__setitem__("new", counts["new"] + 1)
    )

    masked.set_mask(0.0)
    counts.update(base=0, new=0)
    out0 = masked(x_tensor)
    assert counts == {"base": 1, "new": 0}, "mask=0 must call only base"

    masked.set_mask(1.0)
    counts.update(base=0, new=0)
    out1 = masked(x_tensor)
    assert counts == {"base": 0, "new": 1}, "mask=1 must call only new"

    masked.set_mask(0.5)
    counts.update(base=0, new=0)
    _ = masked(x_tensor)
    assert counts == {"base": 1, "new": 1}, "0<mask<1 must call both"

    # Output is the live branch's output at a committed mask (deterministic axes).
    assert torch.allclose(out0, base(x_tensor), atol=1e-6)
    assert torch.allclose(out1, new(x_tensor), atol=1e-6)


@pytest.mark.unit
def test_masked_cross_gates_branch_calls_by_mask() -> None:
    """Stage-1 compute contract for MaskedCross: mask==0 runs ONLY base,
    mask==1 runs ONLY new, 0<mask<1 runs BOTH. Counting stub CrossConnections
    with the (x, prior) signature verify the dormant branch's forward is
    SKIPPED at a committed mask -- this removes the wasted base forward that
    the 6 HyperCross layers paid at mask==1. Byte-equivalence: mask=0 output
    == base(x, prior), mask=1 output == new(x, prior).
    """
    from evolutionai.core.interfaces.axes import CrossConnection

    class _CountingCross(CrossConnection):
        def __init__(self, tag: float) -> None:
            super().__init__()
            self.calls = 0
            self.tag = tag

        def forward(self, x: Tensor, prior: object) -> Tensor:
            self.calls += 1
            return x + self.tag

    x = torch.randn(BATCH, SEQ_LEN, DIM)
    priors = [torch.randn(BATCH, SEQ_LEN, DIM) for _ in range(3)]

    base, new = _CountingCross(1.0), _CountingCross(2.0)
    masked = MaskedCross(base=base, new=new)

    masked.set_mask(0.0)
    base.calls, new.calls = 0, 0
    out0 = masked(x, priors)
    assert (base.calls, new.calls) == (1, 0), "mask=0 must call only base"
    assert torch.equal(out0, base(x, priors))
    base.calls, new.calls = 0, 0

    masked.set_mask(1.0)
    base.calls, new.calls = 0, 0
    out1 = masked(x, priors)
    assert (base.calls, new.calls) == (0, 1), "mask=1 must call only new"
    assert torch.equal(out1, new(x, priors))
    base.calls, new.calls = 0, 0

    masked.set_mask(0.5)
    base.calls, new.calls = 0, 0
    _ = masked(x, priors)
    assert (base.calls, new.calls) == (1, 1), "0<mask<1 must call both"


@pytest.mark.unit
def test_masked_cross_gates_branch_calls_by_mask_cuda() -> None:
    """CUDA leg of the MaskedCross gating + byte-equivalence contract."""
    if not torch.cuda.is_available():
        pytest.skip("GPU mandatory for real-flow MaskedCross gating test")
    from evolutionai.core.interfaces.axes import CrossConnection

    class _CountingCross(CrossConnection):
        def __init__(self, tag: float) -> None:
            super().__init__()
            self.calls = 0
            self.tag = tag

        def forward(self, x: Tensor, prior: object) -> Tensor:
            self.calls += 1
            return x + self.tag

    dev = torch.device("cuda")
    x = torch.randn(BATCH, SEQ_LEN, DIM, device=dev)
    priors = [torch.randn(BATCH, SEQ_LEN, DIM, device=dev) for _ in range(3)]

    base, new = _CountingCross(1.0), _CountingCross(2.0)
    masked = MaskedCross(base=base, new=new).to(dev)

    masked.set_mask(0.0)
    base.calls, new.calls = 0, 0
    out0 = masked(x, priors)
    assert (base.calls, new.calls) == (1, 0)
    assert torch.equal(out0, base(x, priors))
    base.calls, new.calls = 0, 0

    masked.set_mask(1.0)
    base.calls, new.calls = 0, 0
    out1 = masked(x, priors)
    assert (base.calls, new.calls) == (0, 1)
    assert torch.equal(out1, new(x, priors))
    base.calls, new.calls = 0, 0

    masked.set_mask(0.5)
    base.calls, new.calls = 0, 0
    _ = masked(x, priors)
    assert (base.calls, new.calls) == (1, 1)


@pytest.mark.unit
def test_mask_set_mask_clamp() -> None:
    """set_mask clamps values to [0, 1] (probabilities)."""
    from evolutionai.model.wrappers.masked_block import MaskedBlock as MB

    base = IdentityBlock(dim=DIM)
    masked = MB(base=base, new=base)
    masked.set_mask(-0.5)
    assert float(masked.mask.detach().reshape(-1)[0]) == 0.0
    masked.set_mask(1.5)
    assert float(masked.mask.detach().reshape(-1)[0]) == 1.0


@pytest.mark.unit
def test_learnable_gate_projection_clamps_parameter() -> None:
    """Trainable MSG gates are projected into the accepted probability range."""
    masked = MaskedBlock(
        base=IdentityBlock(dim=DIM),
        new=IdentityBlock(dim=DIM),
        learnable_gate=True,
    )

    with torch.no_grad():
        masked.mask.fill_(-0.25)
    assert masked.gate_raw_value() == pytest.approx(-0.25)
    assert masked.gate_effective_value() == 0.0
    masked.project_learnable_gate_()
    assert masked.gate_raw_value() == 0.0

    with torch.no_grad():
        masked.mask.fill_(1.25)
    assert masked.gate_effective_value() == 1.0
    masked.project_learnable_gate_()
    assert masked.gate_raw_value() == 1.0


@pytest.mark.unit
def test_learnable_gate_projection_clamps_schedule_free_state() -> None:
    """Projection also clamps schedule-free gate copies used by eval_point."""
    masked = MaskedBlock(
        base=IdentityBlock(dim=DIM),
        new=IdentityBlock(dim=DIM),
        learnable_gate=True,
    )

    class _Optim:
        def __init__(self) -> None:
            self.state = {
                masked.mask: {
                    "x": torch.tensor([-0.5]),
                    "y": torch.tensor([1.5]),
                    "z": torch.tensor([2.5]),
                    "m": torch.tensor([9.0]),
                }
            }

    with torch.no_grad():
        masked.mask.fill_(1.25)
    optim = _Optim()

    masked.project_learnable_gate_(optim)

    assert masked.gate_raw_value() == 1.0
    assert float(optim.state[masked.mask]["x"][0]) == 0.0
    assert float(optim.state[masked.mask]["y"][0]) == 1.0
    assert float(optim.state[masked.mask]["z"][0]) == 1.0
    assert float(optim.state[masked.mask]["m"][0]) == 9.0
