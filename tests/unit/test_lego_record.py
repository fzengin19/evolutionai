"""Phase 9a Lego + ArchitectureRecord round-trip tests.

Coverage map (plan section A.1, A.3 + user-acceptance criteria):
- Test B: a real ``MindNetwork`` with a docked Lego (block 1 is a
  ``MaskedBlock(IdentityBlock, LegoBlockImpl)``) produces a BYTE-EXACT
  forward when the MaskedBlock is at ``mask=0``. This is the
  acceptance criterion for "function-preserving at insertion time"
  and is the strongest evidence that the Phase 9a lego dock did not
  regress the depth_add insertion machine (which has the same shape
  at evolutionai/mutation/operators/depth_add.py:79-81).
- Test D: a heterojen ``MindNetwork`` that mixes plain ``MaskedBlock``
  AND ``MaskedBlock(IdentityBlock, LegoBlockImpl)`` blocks (the
  ``C_hybrid`` preset at block index 1) round-trips through
  ``ArchitectureRecord`` capture/rebuild with byte-exact state-dict
  strict load. This catches the "C_hybrid hetereogen regression"
  that the legacy single-triplet block_specs capture path could not
  distinguish from a uniform triplet.
- trainable_island contract: ``LegoBlockImpl.trainable_island`` must
  yield ONLY the Lego's own parameters; it MUST NOT yield the
  ``IdentityBlock`` / ``MaskWrapper.mask`` / parent parameters, and
  it MUST NOT be empty.
"""

from __future__ import annotations

import pytest
import torch

from evolutionai.config.growth import resolve_lego_preset
from evolutionai.core.types.records import ArchitectureRecord
from evolutionai.model import record as record_module
from evolutionai.model.lego.block import LegoBlockImpl
from evolutionai.model.lego.spec import build_lego_spec
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.model.wrappers.masked_cross import MaskedCross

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
            "gate_type": spec.gate_type,
            "exit_gate": spec.exit_gate,
            "exit_gate_max_iters": spec.exit_gate_max_iters,
            "extras": dict(spec.extras),
        }
    }


def _build_heterojen_network() -> MindNetwork:
    """Two-block network: block 0 = plain, block 1 = Lego C_hybrid."""
    torch.manual_seed(0)
    block_specs = (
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
    cross_specs = ({"cross": "none"}, {"cross": "none"})
    lego_specs = (None, _lego_dict("dev"))
    return MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=2,
        block_specs=block_specs,
        cross_specs=cross_specs,
        lego_specs=lego_specs,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )


@pytest.mark.unit
def test_real_network_dock_mask_zero_is_byte_exact_passthrough() -> None:
    """Test B: a docked Lego at ``mask=0`` is byte-exact passthrough.

    The network is the heterojen ``_build_heterojen_network`` form
    (block 0 plain, block 1 Lego). We build a parallel plain-only
    MindNetwork with the same architecture but block 1 replaced by a
    strict ``MaskedBlock(IdentityBlock, IdentityBlock)``. Both
    networks are constructed from the same RNG seed so block 0
    (plain) and the rest of the topology match. Block 1 collapses to
    ``IdentityBlock`` (base) blended with weight 1.0, so the network
    output must equal what the network would produce if block 1 were
    simply identity (passthrough).

    The outputs of the two networks must be BYTE-EXACT (not just
    close).
    """
    torch.manual_seed(0)
    lego_net = _build_heterojen_network()
    lego_net.eval()

    torch.manual_seed(0)
    plain_block_specs = (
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
    plain_cross_specs = ({"cross": "none"}, {"cross": "none"})
    plain_net = MindNetwork(
        dim=DIM,
        vocab_size=VOCAB_SIZE,
        max_seq_len=MAX_SEQ_LEN,
        n_blocks=2,
        block_specs=plain_block_specs,
        cross_specs=plain_cross_specs,
        lego_specs=(None, None),
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
    )
    plain_net.blocks[1] = MaskedBlock(
        base=IdentityBlock(dim=DIM), new=IdentityBlock(dim=DIM)
    )
    plain_net.cross_connections[1] = MaskedCross(
        base=AxisRegistry.default().build_cross("none", dim=DIM),
        new=AxisRegistry.default().build_cross("none", dim=DIM),
    )
    plain_net.blocks[1].set_mask(0.0)
    plain_net.cross_connections[1].set_mask(0.0)
    plain_net.eval()

    lego_block_1 = lego_net.blocks[1]
    assert isinstance(lego_block_1, MaskedBlock)
    lego_block_1.set_mask(0.0)
    lego_cross_1 = lego_net.cross_connections[1]
    lego_cross_1.set_mask(0.0)

    torch.manual_seed(123)
    tokens = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN))
    with torch.no_grad():
        plain_out = plain_net(tokens)
        lego_out = lego_net(tokens)
    assert torch.equal(plain_out, lego_out), (
        "mask=0 dock on the Lego block must produce a byte-exact "
        "IdentityBlock passthrough on a real MindNetwork"
    )


@pytest.mark.unit
def test_lego_trainable_island_excludes_base_and_mask() -> None:
    """The trainable_island iterator must NOT include the
    ``IdentityBlock`` base, the ``MaskWrapper.mask`` buffer, or any
    parent module parameter. It MUST yield at least one parameter.

    The Lego's own inner Blocks are the only parameters that should
    show up -- they are what the upper-level growth controller will
    train during a probe (Phase 10).
    """
    preset = resolve_lego_preset("warm")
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

    island_params = list(lego.trainable_island)
    lego_params = [p for p in lego.parameters() if p.numel() > 0]
    base_params = list(identity_base.parameters())
    wrapper_params = list(wrapper.parameters())

    lego_param_ids = {id(p) for p in lego_params}
    wrapper_non_lego_ids = {id(p) for p in wrapper_params if id(p) not in lego_param_ids}

    assert island_params, "trainable_island must yield at least one parameter"
    assert {id(p) for p in island_params} == lego_param_ids, (
        "trainable_island must include only LegoBlockImpl's own parameters"
    )
    assert {id(p) for p in base_params} == set(), (
        "IdentityBlock carries no trainable parameters; this is a wiring invariant"
    )
    assert {id(p) for p in island_params}.isdisjoint({id(p) for p in base_params}), (
        "trainable_island must not include IdentityBlock / base parameters"
    )
    assert {id(p) for p in island_params}.isdisjoint(wrapper_non_lego_ids), (
        "trainable_island must not include MaskWrapper mask buffer or wrapper attrs"
    )


@pytest.mark.unit
def test_insert_is_function_preserving_reads_live_owner_state() -> None:
    """``LegoBlockImpl.insert_is_function_preserving`` MUST read the
    parent ``MaskedBlock``'s live state, not the Lego's own
    ``_modules`` (where the parent never appears as a child).

    Three concrete checks against a real ``MaskedBlock(IdentityBlock,
    LegoBlockImpl)`` wrapper:

      1. ``mask=0`` AND ``base=IdentityBlock`` -> ``True``.
      2. ``mask=1`` -> ``False`` (Lego is committed; insertion
         machine is no longer function-preserving).
      3. Free-standing Lego with NO owner -> ``False`` (defensive:
         Phase 10 GrowthController must not falsely trust an owner-
         less Lego).
    """
    preset = resolve_lego_preset("warm")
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

    wrapper.set_mask(0.0)
    assert lego.insert_is_function_preserving() is True, (
        "mask=0 + base=IdentityBlock must report function-preserving"
    )

    wrapper.set_mask(1.0)
    assert lego.insert_is_function_preserving() is False, (
        "mask=1 must NOT report function-preserving (the Lego is "
        "committed; the insertion-machine guarantee no longer holds)"
    )

    free_lego = LegoBlockImpl(
        spec,
        dim=DIM,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        registry=AxisRegistry.default(),
    )
    assert free_lego.insert_is_function_preserving() is False, (
        "an owner-less Lego must report False, not silently return True"
    )


@pytest.mark.unit
def test_c_hybrid_heterojen_record_round_trip_strict_load() -> None:
    """Test D: a ``C_hybrid`` heterojen plain+Lego network round-trips
    through ``ArchitectureRecord`` capture/rebuild + ``state_dict``
    strict load byte-exactly.

    The network has two blocks: block 0 = plain ``MaskedBlock``,
    block 1 = ``MaskedBlock(IdentityBlock, LegoBlockImpl)`` with the
    C_hybrid preset (softmax + mamba). After capture/rebuild the
    rebuilt network must produce the same logits as the original on
    the same input tokens; this proves the per-block ``lego_specs``
    payload in ``ArchitectureRecord`` survives the rebuild path.
    """
    net = _build_heterojen_network()
    net.eval()

    rec: ArchitectureRecord = record_module.capture(net)
    assert rec.lego_specs is not None
    assert rec.lego_specs[0] is None
    assert isinstance(rec.lego_specs[1], dict)
    assert rec.lego_specs[1]["spec"]["name"] == "C_hybrid"
    assert rec.lego_specs[1]["spec"]["hyper_ports"] == [0]
    assert len(rec.lego_specs[1]["spec"]["layers"]) == 2
    assert rec.lego_specs[1]["spec"]["layers"][1]["attention"] == "mamba"
    assert rec.lego_specs[1]["spec"]["gate_type"] == "plastic", (
        "build_lego_spec must propagate gate_type (Phase 9.5 audit fix)"
    )

    rebuilt = record_module.rebuild(rec)
    rebuilt.load_state_dict(net.state_dict(), strict=True)
    rebuilt.eval()

    torch.manual_seed(42)
    tokens = torch.randint(0, VOCAB_SIZE, (2, MAX_SEQ_LEN))
    with torch.no_grad():
        original = net(tokens)
        roundtrip = rebuilt(tokens)
    assert torch.equal(original, roundtrip), (
        "C_hybrid plain+Lego network must round-trip byte-exactly through "
        "ArchitectureRecord capture/rebuild + state_dict strict load"
    )


@pytest.mark.unit
def test_depth_add_capture_rebuild_round_trip() -> None:
    """After a real ``depth_add`` mutation, the topology cache
    (``n_layers`` / ``n_blocks`` / ``_per_block_lego_specs``) must
    stay in sync with ``self.blocks`` -- otherwise ``record.capture``
    produces a self-contradictory record that ``record.rebuild``
    rejects (Phase 9.5 audit fix).

    Concretely:
      1. Build a 2-block plain MindNetwork.
      2. Apply ``DepthAddOperator`` at index 1.
      3. ``record.capture(net)`` -- record.n_blocks must equal
         ``len(net.blocks)`` (3) and ``len(record.lego_specs)``
         must equal 3.
      4. ``record.rebuild(rec)`` returns a fresh 3-block network
         with no raise.

    The plain-Block base-type identity (which ``depth_add``
    sets to ``IdentityBlock`` so ``mask=0`` is byte-exact) is a
    Phase-9a invariant; the strict-``state_dict`` round-trip for
    a Lego-docked network is verified separately by
    ``test_c_hybrid_heterojen_record_round_trip_strict_load``
    above (the Lego paradigm's only growth path). Plain-Block
    strict-load is intentionally out of scope here (Faz-10
    growth path replaces plain ``depth_add`` with the Lego
    paradigm).
    """
    torch.manual_seed(0)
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
    cross_specs = tuple({"cross": "none"} for _ in range(2))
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

    from evolutionai.core.types.descriptors import MutationDescriptor, MutationKind
    from evolutionai.mutation.init.function_preserving import FunctionPreservingInit
    from evolutionai.mutation.operators.depth_add import DepthAddOperator

    DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=1),
        FunctionPreservingInit(),
    )
    assert len(net.blocks) == 3

    rec = record_module.capture(net)
    assert rec.n_blocks == 3
    assert len(rec.block_specs) == 3
    assert rec.lego_specs is not None
    assert len(rec.lego_specs) == 3
    assert len(net._per_block_lego_specs) == 3

    rebuilt = record_module.rebuild(rec)
    assert rebuilt is not None
    assert len(rebuilt.blocks) == 3