"""ArchitectureRecord capture / rebuild round-trip tests (plan §3.2, §5.0 #6)."""

from __future__ import annotations

import pytest
import torch
from evolutionai.core.types.records import ArchitectureRecord
from evolutionai.model import record as record_module
from evolutionai.model.network import MindNetwork
from evolutionai.model.record import _read_axis_kind
from evolutionai.model.registry import AxisRegistry

DIM = 64
VOCAB_SIZE = 512
MAX_SEQ_LEN = 128
N_BLOCKS = 2
N_HEADS = 4
HEAD_DIM = DIM // N_HEADS

BLOCK_SPECS = (
    {
        "position": "rope",
        "attention": "softmax",
        "ffn": "swiglu",
        "norm": "pre_rms",
        "cross": "none",
    },
    {
        "position": "rope",
        "attention": "softmax",
        "ffn": "swiglu",
        "norm": "pre_rms",
        "cross": "none",
    },
)
CROSS_SPECS = ({"cross": "none"}, {"cross": "none"})


def _build_network() -> MindNetwork:
    return MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=N_BLOCKS,
        block_specs=BLOCK_SPECS,
        cross_specs=CROSS_SPECS,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )


@pytest.fixture
def network() -> MindNetwork:
    return _build_network()


@pytest.mark.unit
def test_capture_returns_architecture_record(network: MindNetwork) -> None:
    rec = record_module.capture(network)

    assert isinstance(rec, ArchitectureRecord)
    assert rec.n_blocks == N_BLOCKS
    assert rec.dim == DIM
    assert rec.vocab_size == VOCAB_SIZE
    assert rec.max_seq_len == MAX_SEQ_LEN
    assert len(rec.block_specs) == N_BLOCKS
    assert len(rec.cross_specs) == N_BLOCKS
    for spec in rec.block_specs:
        assert isinstance(spec, dict)
        assert {"position", "attention", "ffn", "norm", "cross"} <= set(spec.keys())
    for spec in rec.cross_specs:
        assert isinstance(spec, dict)
        assert "cross" in spec


@pytest.mark.unit
def test_capture_is_deterministic(network: MindNetwork) -> None:
    rec_a = record_module.capture(network)
    rec_b = record_module.capture(network)

    assert rec_a == rec_b
    assert rec_a.block_specs == rec_b.block_specs
    assert rec_a.cross_specs == rec_b.cross_specs
    assert rec_a.n_blocks == rec_b.n_blocks
    assert rec_a.dim == rec_b.dim
    assert rec_a.vocab_size == rec_b.vocab_size
    assert rec_a.max_seq_len == rec_b.max_seq_len


@pytest.mark.unit
def test_capture_block_specs_match_network(network: MindNetwork) -> None:
    rec = record_module.capture(network)

    assert len(rec.block_specs) == len(network.blocks)
    for captured_spec, block in zip(rec.block_specs, network.blocks, strict=True):
        assert captured_spec["position"] == block.position.kind
        assert captured_spec["attention"] == block.attention.kind
        assert captured_spec["ffn"] == block.ffn.kind
        assert captured_spec["norm"] == block.norm.kind
        assert captured_spec["cross"] == block.cross.kind


@pytest.mark.unit
def test_rebuild_returns_mind_network(network: MindNetwork) -> None:
    rec = record_module.capture(network)
    rebuilt = record_module.rebuild(rec)

    assert isinstance(rebuilt, MindNetwork)
    assert isinstance(rebuilt, torch.nn.Module)
    assert len(rebuilt.blocks) == N_BLOCKS
    assert rebuilt.dim == DIM


@pytest.mark.unit
def test_round_trip_state_dict_byte_exact(network: MindNetwork) -> None:
    rec = record_module.capture(network)
    rebuilt = record_module.rebuild(rec, registry=AxisRegistry.default())

    original_sd = network.state_dict()
    rebuilt_sd = rebuilt.state_dict()

    rebuilt.load_state_dict(original_sd, strict=True)

    assert set(rebuilt_sd.keys()) == set(original_sd.keys())

    for key in original_sd:
        assert key in rebuilt_sd
        assert original_sd[key].shape == rebuilt_sd[key].shape
        assert torch.equal(original_sd[key], rebuilt_sd[key])


@pytest.mark.unit
def test_round_trip_preserves_asymmetric_masked_cross() -> None:
    """A dock-style cross must keep both branches across record rebuild.

    The growth A/B uses ``MaskedCross(base=none, new=hyper, mask=1)`` for
    the newly docked Lego. Capturing only the active branch would rebuild
    it as ``hyper -> hyper`` and lose the function-preserving base branch.
    """
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "none",
        }
        for _ in range(2)
    )
    cross_specs = (
        {"cross": "none"},
        {
            "cross": "hyper",
            "base_cross": "none",
            "new_cross": "hyper",
            "mask": 1.0,
        },
    )
    net = MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=2,
        block_specs=block_specs,
        cross_specs=cross_specs,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )
    with torch.no_grad():
        net.cross_connections[1].new.proj.weight.fill_(0.01)
        net.cross_connections[1].new.proj.bias[:DIM].fill_(1.1)
        net.cross_connections[1].new.proj.bias[DIM:].fill_(0.1)

    rec = record_module.capture(net)
    assert rec.cross_specs[1] == {
        "cross": "hyper",
        "base_cross": "none",
        "new_cross": "hyper",
        "mask": 1.0,
    }

    rebuilt = record_module.rebuild(rec)
    rebuilt.load_state_dict(net.state_dict(), strict=True)
    tokens = torch.randint(0, VOCAB_SIZE, (2, 16))
    with torch.no_grad():
        assert torch.equal(net(tokens), rebuilt(tokens))


@pytest.mark.unit
def test_rebuild_unknown_kind_raises() -> None:
    bogus = ArchitectureRecord(
        n_blocks=1,
        block_specs=(
            {
                "position": "rope",
                "attention": "softmax",
                "ffn": "swiglu",
                "norm": "pre_rms",
                "cross": "this_kind_does_not_exist",
            },
        ),
        cross_specs=({"cross": "none"},),
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )

    with pytest.raises((KeyError, ValueError)):
        record_module.rebuild(bogus, registry=AxisRegistry.default())


@pytest.mark.unit
def test_round_trip_with_custom_registry(network: MindNetwork) -> None:
    enriched = AxisRegistry.default()
    enriched.register(
        "extra_position_alias",
        enriched.build_position,
    )

    rec = record_module.capture(network)
    rebuilt = record_module.rebuild(rec, registry=enriched)

    assert isinstance(rebuilt, MindNetwork)
    assert len(rebuilt.blocks) == N_BLOCKS

    original_sd = network.state_dict()
    rebuilt.load_state_dict(original_sd, strict=True)

    for key in original_sd:
        assert torch.equal(rebuilt.state_dict()[key], original_sd[key])


@pytest.mark.unit
def test_round_trip_preserves_factorized_emb_rank() -> None:
    """F1 regression: ``ArchitectureRecord.factorized_emb_rank`` must persist.

    A rebuild that drops ``factorized_emb_rank`` would silently switch
    ``embed`` from ``FactorizedEmbedding`` back to plain ``nn.Embedding``,
    making state_dict strict-load fail with a key mismatch
    (Missing ``embed.weight`` / Unexpected ``embed.factor``,
    ``embed.proj.weight``, ``embed.head_weight``).
    """
    net = MindNetwork(
        dim=64,
        vocab_size=128,
        max_seq_len=64,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        n_blocks=N_BLOCKS,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        registry=AxisRegistry.default(),
        factorized_emb_rank=8,
    )
    rec = record_module.capture(net)
    assert rec.factorized_emb_rank == 8
    rebuilt = record_module.rebuild(rec)
    assert rebuilt.factorized_emb_rank == 8
    result = rebuilt.load_state_dict(net.state_dict(), strict=True)
    assert len(result.missing_keys) == 0
    assert len(result.unexpected_keys) == 0


@pytest.mark.unit
def test_round_trip_preserves_non_default_n_heads_and_head_dim() -> None:
    """F2 regression: ``ArchitectureRecord.n_heads`` / ``head_dim`` must persist.

    A rebuild that derives ``head_dim = dim // 4`` would produce a
    structurally different attention for any non-default configuration
    (e.g. ``dim=80, n_heads=5, head_dim=16``), even when the strict-load
    happens to succeed for the dim=64 fixture. Persist the captured
    values so the rebuild is bit-identical to the original.
    """
    net = MindNetwork(
        dim=80,
        vocab_size=128,
        max_seq_len=64,
        n_heads=5,
        head_dim=16,
        n_blocks=N_BLOCKS,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        registry=AxisRegistry.default(),
    )
    rec = record_module.capture(net)
    assert rec.n_heads == 5
    assert rec.head_dim == 16
    rebuilt = record_module.rebuild(rec)
    assert rebuilt.n_heads == 5
    assert rebuilt.head_dim == 16
    result = rebuilt.load_state_dict(net.state_dict(), strict=True)
    assert len(result.missing_keys) == 0
    assert len(result.unexpected_keys) == 0


@pytest.mark.unit
def test_init_embedding_grow_on_factorized_embedding() -> None:
    """F3 regression: ``init_embedding`` grow on ``FactorizedEmbedding``
    must read ``head_weight`` from the EXISTING module, not the
    freshly-constructed replacement, so existing rows are preserved
    bit-exactly and the new embed has the right shape.
    """
    net = MindNetwork(
        dim=64,
        vocab_size=128,
        max_seq_len=64,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        n_blocks=N_BLOCKS,
        position_kind="rope",
        attention_kind="softmax",
        ffn_kind="swiglu",
        norm_kind="pre_rms",
        cross_kind="none",
        registry=AxisRegistry.default(),
        factorized_emb_rank=8,
    )
    old_factor_first_row = net.embed.factor.data[0].clone()
    old_proj_weight_first_row = net.embed.proj.weight.data[0].clone()
    net.init_embedding(num_tokens=200)
    assert torch.equal(net.embed.factor.data[0], old_factor_first_row)
    assert torch.equal(net.embed.proj.weight.data[0], old_proj_weight_first_row)
    tokens = torch.randint(0, 200, (2, 8))
    logits = net(tokens)
    assert logits.shape == (2, 8, 200)


# ---------------------------------------------------------------------------
# Heterogeneous-block round-trip (plan section 5.0 invariant #6).
# Regression: the legacy rebuild path silently coerced every block to the
# first captured spec; a mixed [softmax, mamba] architecture would
# produce [softmax, softmax] and break strict state-dict load. The fix
# forwards the full block_specs tuple to MindNetwork.
# ---------------------------------------------------------------------------

_MIXED_BLOCK_SPECS = (
    {
        "position": "rope",
        "attention": "softmax",
        "ffn": "swiglu",
        "norm": "pre_rms",
        "cross": "none",
    },
    {
        "position": "rope",
        "attention": "mamba",
        "ffn": "swiglu",
        "norm": "pre_rms",
        "cross": "none",
    },
)
_MIXED_CROSS_SPECS = ({"cross": "none"}, {"cross": "none"})


def _build_mixed_block_network() -> MindNetwork:
    return MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        block_specs=_MIXED_BLOCK_SPECS,
        cross_specs=_MIXED_CROSS_SPECS,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )


@pytest.mark.unit
def test_capture_preserves_heterogeneous_block_specs() -> None:
    """``capture`` must record each block's kind independently.

    Verifies that a heterogeneous [softmax, mamba] architecture is
    captured as two distinct specs (not a single uniform spec).
    """
    net = _build_mixed_block_network()
    rec = record_module.capture(net)

    assert len(rec.block_specs) == 2
    assert rec.block_specs[0]["attention"] == "softmax"
    assert rec.block_specs[1]["attention"] == "mamba"
    assert rec.block_specs[0] != rec.block_specs[1]


@pytest.mark.unit
def test_rebuild_heterogeneous_blocks_per_block() -> None:
    """``rebuild`` must restore the captured heterogeneous architecture.

    Pre-fix this returned [softmax, softmax] (every block coerced to
    block_specs[0]). Post-fix the rebuilt network has [softmax, mamba].
    """
    net = _build_mixed_block_network()
    rec = record_module.capture(net)
    rebuilt = record_module.rebuild(rec, registry=AxisRegistry.default())

    assert len(rebuilt.blocks) == 2
    assert _read_axis_kind(rebuilt.blocks[0].attention) == "softmax"
    assert _read_axis_kind(rebuilt.blocks[1].attention) == "mamba"


@pytest.mark.unit
def test_round_trip_heterogeneous_state_dict_byte_exact() -> None:
    """``rebuild`` then ``load_state_dict(strict=True)`` recovers weights
    bit-exactly for a mixed [softmax, mamba] architecture (invariant #6).

    Pre-fix this raised ``RuntimeError: Error(s) in loading state_dict``
    because the rebuilt network expected qkv params for block 1 but the
    captured state-dict had mamba's ``A_log`` / ``dt_log``.
    """
    torch.manual_seed(0)
    net = _build_mixed_block_network()
    rec = record_module.capture(net)

    torch.manual_seed(1)
    rebuilt = record_module.rebuild(rec, registry=AxisRegistry.default())

    original_sd = net.state_dict()
    rebuilt_sd = rebuilt.state_dict()

    assert set(rebuilt_sd.keys()) == set(original_sd.keys())

    rebuilt.load_state_dict(original_sd, strict=True)

    for key in original_sd:
        assert torch.equal(original_sd[key], rebuilt_sd[key]), f"weight mismatch on key {key!r}"
