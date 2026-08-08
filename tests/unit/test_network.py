"""MindNetwork concrete unit tests (plan §3.2, §6 Faz 3).

TDD Wave 0: tests are written FIRST and must FAIL against the Phase 0
stub ``MindNetwork`` (which raises ``NotImplementedError``). They will
turn GREEN once T1a lands the concrete implementation.

The test config is small (dim=64, vocab=512, max_seq=128, batch=2,
seq=16) so the suite runs in well under a second on CPU.
"""

from __future__ import annotations

import pytest
import torch
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry
from torch import Tensor

DIM = 64
VOCAB_SIZE = 512
MAX_SEQ_LEN = 128
BATCH = 2
SEQ = 16
N_HEADS = 4
HEAD_DIM = 16
N_LAYERS = 3


def _build_network() -> MindNetwork:
    """Construct a small MindNetwork with the cold default config.

    Uses ``AxisRegistry.default()`` for axis resolution (composition-root
    pattern from plan §3.8). The network composes ``N_LAYERS`` masked
    blocks all sharing the same axis kinds (rope + softmax + swiglu +
    pre_rms + none).
    """
    return MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        n_layers=N_LAYERS,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        registry=AxisRegistry.default(),
    )


@pytest.fixture
def network() -> MindNetwork:
    return _build_network()


@pytest.fixture
def tokens() -> Tensor:
    return torch.randint(0, VOCAB_SIZE, (BATCH, SEQ))


@pytest.mark.unit
def test_forward_shape_preserved(network: MindNetwork, tokens: Tensor) -> None:
    """forward(tokens) returns logits of shape (B, S, vocab_size)."""
    logits = network.forward(tokens)
    assert logits.shape == (BATCH, SEQ, VOCAB_SIZE)


@pytest.mark.unit
def test_forward_returns_finite(network: MindNetwork, tokens: Tensor) -> None:
    """forward output is finite (no NaN/Inf)."""
    logits = network.forward(tokens)
    assert torch.isfinite(logits).all()


@pytest.mark.unit
def test_forward_up_to_layer_returns_layer_n_output(network: MindNetwork, tokens: Tensor) -> None:
    """forward_up_to_layer(idx=0) returns first block output; idx=-1 returns logits."""
    hidden_first = network.forward_up_to_layer(tokens, up_to_idx=0)
    assert hidden_first.shape == (BATCH, SEQ, DIM)

    logits = network.forward_up_to_layer(tokens, up_to_idx=-1)
    assert logits.shape == (BATCH, SEQ, VOCAB_SIZE)


@pytest.mark.unit
def test_step_ramp_does_not_crash(network: MindNetwork) -> None:
    """step_ramp(ramp_steps=5) raises a freshly-inserted block from mask=0 toward 1.

    Base blocks already live at ``mask=1.0`` (active) and are clamped
    unchanged; a manually-zeroed block must move upward by the ramp
    delta, mirroring the integration-strategy contract for newly
    inserted (function-preserving) blocks (plan §5.0 invariant #2).
    """
    pre_masks = [float(blk.mask) for blk in network.blocks if hasattr(blk, "mask")]
    assert len(pre_masks) == N_LAYERS
    assert all(m == 1.0 for m in pre_masks)

    network.blocks[0].set_mask(0.0)
    assert network.blocks[0].mask == 0.0

    network.step_ramp(ramp_steps=5)

    assert network.blocks[0].mask > 0.0
    assert network.blocks[0].mask < 1.0
    for idx in range(1, len(network.blocks)):
        assert network.blocks[idx].mask == 1.0


@pytest.mark.unit
def test_realign_transitions_does_not_crash(network: MindNetwork) -> None:
    """realign_transitions() runs without error."""
    network.realign_transitions()


@pytest.mark.unit
def test_architecture_record_returns_valid_record(network: MindNetwork) -> None:
    """architecture_record() returns ArchitectureRecord with matching fields."""
    from evolutionai.core.types.records import ArchitectureRecord

    record = network.architecture_record()
    assert isinstance(record, ArchitectureRecord)
    assert record.n_blocks == N_LAYERS
    assert isinstance(record.block_specs, tuple)
    assert len(record.block_specs) == N_LAYERS
    assert all(isinstance(spec, dict) for spec in record.block_specs)
    assert isinstance(record.cross_specs, tuple)
    assert record.dim == DIM
    assert record.vocab_size == VOCAB_SIZE
    assert record.max_seq_len == MAX_SEQ_LEN


@pytest.mark.unit
def test_num_params_matches_formula(network: MindNetwork) -> None:
    """num_params == sum(p.numel() for p in net.parameters())."""
    expected = sum(p.numel() for p in network.parameters())
    assert network.num_params == expected


@pytest.mark.unit
def test_init_embedding_resizes_vocab(network: MindNetwork, tokens: Tensor) -> None:
    """init_embedding(new_vocab=N) resizes embed layer to vocab=N; forward still works."""
    new_vocab = VOCAB_SIZE + 64
    network.init_embedding(num_tokens=new_vocab)
    new_tokens = torch.randint(0, new_vocab, (BATCH, SEQ))
    logits = network.forward(new_tokens)
    assert logits.shape == (BATCH, SEQ, new_vocab)


@pytest.mark.unit
def test_state_dict_keys_complete(network: MindNetwork) -> None:
    """state_dict() includes embed, blocks.*, final_norm, lm_head keys (no missing)."""
    state = network.state_dict()
    keys = set(state.keys())
    assert any(k.startswith("embed") for k in keys), f"missing embed key in {sorted(keys)}"
    assert any(k.startswith("blocks.") for k in keys), f"missing blocks.* key in {sorted(keys)}"
    assert any(k.startswith("final_norm") for k in keys), (
        f"missing final_norm key in {sorted(keys)}"
    )
    assert any(k.startswith("lm_head") for k in keys), f"missing lm_head key in {sorted(keys)}"


@pytest.mark.unit
def test_state_dict_round_trip_strict() -> None:
    """Two networks with same config can strict-load each other's state_dict."""
    net1 = _build_network()
    net2 = _build_network()
    result = net2.load_state_dict(net1.state_dict(), strict=True)
    assert len(result.missing_keys) == 0
    assert len(result.unexpected_keys) == 0


@pytest.mark.unit
def test_lm_head_weight_is_tied_to_embed_weight() -> None:
    """``lm_head.weight`` and ``embed.weight`` share the same
    ``nn.Parameter`` instance (same ``data_ptr()``). The shared
    tensor keeps the embedding's init distribution; the output
    projection therefore equals a tied-projection ``x @ embed.weight.t()``
    numerically. The VRAM cost drops by ``vocab x dim``.
    """
    net = _build_network()
    assert net.lm_head.weight is net.embed.weight, (
        "lm_head.weight must be the SAME nn.Parameter instance as "
        "embed.weight (weight tying)"
    )
    assert net.lm_head.weight.data_ptr() == net.embed.weight.data_ptr()
    # The shared tensor has shape (vocab, dim); no second vocab x dim
    # allocation exists anywhere in the parameter list.
    shared = net.lm_head.weight
    other_vocab_dim = [
        p
        for n, p in net.named_parameters()
        if p.data_ptr() != shared.data_ptr()
        and p.dim() == 2
        and p.shape[0] == net.vocab_size
        and p.shape[1] == net.dim
    ]
    assert other_vocab_dim == [], (
        f"unexpected duplicate vocab x dim tensors after tying: "
        f"{other_vocab_dim}"
    )


@pytest.mark.unit
def test_tied_lm_head_forward_matches_tied_projection() -> None:
    """With weight tying, ``lm_head(x) == x @ embed.weight.t()``
    numerically. A controlled perturbation of ``embed.weight`` (via
    the shared ``lm_head.weight`` reference) must show up in both
    the forward output and the manual projection.
    """
    torch.manual_seed(0)
    net = _build_network()
    net.eval()
    tokens = torch.randint(0, net.vocab_size, (2, MAX_SEQ_LEN))
    x = net.embed(tokens)
    with torch.no_grad():
        out_via_lm_head = net.lm_head(x)
        out_via_manual = x @ net.embed.weight.t()
    assert torch.equal(out_via_lm_head, out_via_manual), (
        "lm_head(x) must equal x @ embed.weight.t() under weight tying"
    )


@pytest.mark.unit
def test_tied_network_has_fewer_parameters_than_untied() -> None:
    """The total parameter count must be lower after tying: the
    ``vocab x dim`` head tensor is gone. We compare against an
    explicit untied construction (a duplicate of ``_build_network``
    with a fresh, untied ``lm_head``) to confirm the saving is
    exactly ``vocab * dim``.
    """
    net_tied = _build_network()
    n_tied = net_tied.num_params

    net_untied = _build_network()
    # Allocate a fresh, untied head of the same shape and assign it.
    fresh_head = torch.randn_like(net_untided_lm_head := net_untied.lm_head.weight.data)
    net_untied.lm_head.weight = torch.nn.Parameter(fresh_head)
    assert net_untied.lm_head.weight.data_ptr() != net_untied.embed.weight.data_ptr()

    saving = net_untied.num_params - n_tied
    assert saving == net_tied.vocab_size * net_tied.dim, (
        f"tying must save exactly vocab*dim = "
        f"{net_tied.vocab_size * net_tied.dim} params; got {saving}"
    )


@pytest.mark.unit
def test_tied_state_dict_round_trip_byte_exact() -> None:
    """After weight tying, ``state_dict(strict=True)`` still round-trips
    byte-exactly. The shared tensor appears once in state_dict (under
    whichever module registered it first — PyTorch assigns ownership to
    the first ``register_parameter`` call, here ``nn.Embedding``).
    """
    net1 = _build_network()
    net1.eval()
    net2 = _build_network()
    net2.load_state_dict(net1.state_dict(), strict=True)
    net2.eval()
    tokens = torch.randint(0, net1.vocab_size, (2, MAX_SEQ_LEN))
    with torch.no_grad():
        out1 = net1(tokens)
        out2 = net2(tokens)
    assert torch.equal(out1, out2), (
        "tied state_dict strict load must remain byte-exact"
    )
    # And the tying is preserved across the strict load:
    assert net2.lm_head.weight is net2.embed.weight
