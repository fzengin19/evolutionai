"""Phase 9a Lego foundation tests.

Coverage map (plan section A.1 + user-acceptance criteria):
- Test A: an isolated ``LegoBlockImpl`` runs its inner Block stack
  forward without raising and produces a tensor with the expected
  trailing-dim contract.
- Test C: a Lego docked via ``MaskedBlock(IdentityBlock,
  LegoBlockImpl)`` is TRAINABLE end-to-end -- gradients flow into the
  Lego's parameters (NOT into the IdentityBlock base), and ``mask=1``
  routes forward to the new (Lego) branch exclusively.
- Test E: a heterojen plain+Lego ``MindNetwork`` round-trips through
  ``ArchitectureRecord`` capture/rebuild + ``state_dict`` strict load
  + ``StateStoreImpl`` capture/restore byte-exactly.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.config.growth import LEGO_PRESETS, resolve_lego_preset
from evolutionai.core.interfaces.lego import LegoSpec
from evolutionai.core.types.records import ArchitectureRecord
from evolutionai.growth.snapshot import StateStoreImpl
from evolutionai.model import record as record_module
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.lego.spec import build_lego_spec
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock

DIM = 64
VOCAB_SIZE = 64
MAX_SEQ_LEN = 32
N_HEADS = 4
HEAD_DIM = DIM // N_HEADS


def _lego_dict(preset_name: str) -> dict:
    preset = resolve_lego_preset(preset_name)
    spec = build_lego_spec(preset)
    return {
        "spec": {
            "name": spec.name,
            "layers": [dict(layer) for layer in spec.layers],
            "hyper_ports": list(spec.hyper_ports),
            "exit_gate": spec.exit_gate,
            "extras": dict(spec.extras),
        }
    }


def _build_network_with_lego(*, preset_name: str, n_blocks: int = 2) -> MindNetwork:
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(n_blocks)
    )
    cross_specs = tuple({"cross": "none"} for _ in range(n_blocks))
    lego_specs: list[dict | None] = [None] * n_blocks
    lego_specs[1] = _lego_dict(preset_name)
    return MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=n_blocks,
        block_specs=block_specs,
        cross_specs=cross_specs,
        lego_specs=tuple(lego_specs),
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )


@pytest.mark.unit
def test_lego_block_isolated_forward_shape() -> None:
    """Test A: isolated ``LegoBlockImpl`` produces a tensor with the
    expected trailing dim.

    The contract is that ``forward(x, base_taps=())`` returns a tensor
    with the same trailing-dim as ``x``; Phase 9a accepts only the
    passthrough / stacked-Block form.
    """
    preset = LEGO_PRESETS["warm"]
    spec = build_lego_spec(preset)
    lego = LegoBlockImpl(
        spec,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        registry=AxisRegistry.default(),
    )
    lego.eval()
    x = torch.zeros(2, MAX_SEQ_LEN, DIM)
    out = lego(x)
    assert out.shape == x.shape


@pytest.mark.unit
def test_lego_dock_trainable_grads_flow_into_island() -> None:
    """Test C: a docked Lego is trainable; gradients flow into the
    Lego's own parameters and NOT into the ``IdentityBlock`` base.

    The MaskedBlock is configured with ``mask=1.0`` so the forward
    routes exclusively to the new (Lego) branch; the base parameters
    must stay at grad=None because nothing in the forward path
    consumed them.
    """
    preset = LEGO_PRESETS["cold"]
    spec = build_lego_spec(preset)
    lego = LegoBlockImpl(
        spec,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        registry=AxisRegistry.default(),
    )
    identity_base = IdentityBlock(dim=DIM)
    wrapper = MaskedBlock(base=identity_base, new=lego)
    wrapper.set_mask(1.0)

    wrapper.train()
    x = torch.randn(2, MAX_SEQ_LEN, DIM)
    out = wrapper(x)
    assert out.shape == x.shape
    out.sum().backward()

    inner_params = list(lego.inner.parameters())
    assert inner_params, "LegoBlockImpl must carry its own trainable parameters"
    for p in inner_params:
        assert p.grad is not None, "gradients must reach Lego-internal parameters"
    base_params = list(identity_base.parameters())
    assert base_params == [], "IdentityBlock must NOT carry trainable parameters"


@pytest.mark.unit
def test_heterojen_plain_plus_lego_snapshot_round_trip() -> None:
    """Test E: a plain+Lego heterojen ``MindNetwork`` survives
    ``ArchitectureRecord`` capture/rebuild + ``state_dict`` strict
    load + ``StateStoreImpl`` capture/restore byte-exactly.

    The network has 2 blocks: block 0 is plain ``MaskedBlock``,
    block 1 is ``MaskedBlock(IdentityBlock, LegoBlockImpl)``. After
    capture/restore the rebuilt live network must produce the same
    logits on a random batch as the original.
    """
    net = _build_network_with_lego(preset_name="dev", n_blocks=2)
    net.eval()

    rec: ArchitectureRecord = record_module.capture(net)
    assert rec.lego_specs is not None
    assert len(rec.lego_specs) == 2
    assert rec.lego_specs[0] is None
    assert isinstance(rec.lego_specs[1], dict)

    rebuilt = record_module.rebuild(rec)
    rebuilt.load_state_dict(net.state_dict(), strict=True)
    rebuilt.eval()

    torch.manual_seed(0)
    tokens = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN))
    with torch.no_grad():
        original_logits = net(tokens)
        rebuilt_logits = rebuilt(tokens)
    assert torch.equal(original_logits, rebuilt_logits), (
        "rebuild + strict state_dict load must be byte-exact"
    )

    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    store = StateStoreImpl(step=0)
    snap = store.capture(net, optimizer)
    for blk in net.blocks:
        if isinstance(blk, MaskedBlock):
            blk.set_mask(0.5)
    store.restore(net, optimizer, snap, optim_factory=_SGDFactory())
    net.eval()

    with torch.no_grad():
        restored_logits = net(tokens)
    assert torch.equal(restored_logits, original_logits), (
        "StateStoreImpl.restore must recover the captured state byte-exactly"
    )


class _SGDFactory:
    """Minimal ``OptimizerFactory`` stub used only by the test restore path."""

    def build(self, net: torch.nn.Module, *, lr: float) -> torch.optim.Optimizer:
        return torch.optim.SGD(net.parameters(), lr=lr)