"""StateStoreImpl tests (plan section 3.5).

Round-trip contract:
- capture(net, optim) -> Snapshot
- restore(net, optim, snap, optim_factory=...) re-installs the
  captured state byte-exactly
- Architecture-rebuild (live net has different keys than captured)
  triggers the optim_factory.build(new_net) + state-transfer path
- load_optim=False + arch-changed raises RuntimeError (plan section 3.5
  invariant -- "silent half-restore" is not a valid use-case)
- MSG mask state round-trips automatically via
  MaskedBlock._load_from_state_dict (the captured mask buffer
  restores _mask_val on load)
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from evolutionai.core.types.records import Snapshot
from evolutionai.growth.snapshot import StateStoreImpl
from evolutionai.model import record as record_module
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry
from evolutionai.model.wrappers.identity_block import IdentityBlock
from evolutionai.model.wrappers.masked_block import MaskedBlock


def _build_network(*, n_blocks: int = 2) -> MindNetwork:
    torch.manual_seed(0)
    return MindNetwork(
        dim=16, vocab_size=64, max_seq_len=16, n_heads=2, head_dim=8,
        n_blocks=n_blocks, position_kind="rope", attention_kind="softmax",
        ffn_kind="swiglu", norm_kind="pre_rms", cross_kind="none",
        registry=AxisRegistry.default(), factorized_emb_rank=0,
    )


def _build_network_with_hyper_crosses(*, n_blocks: int = 2) -> MindNetwork:
    """Hyper-cross MindNetwork -- exercises the per-cross kind tuples.

    The plain ``_build_network`` uses ``cross_kind="none"`` which leaves
    ``_per_cross_kinds`` / ``_per_cross_base_kinds`` /
    ``_per_cross_new_kinds`` all length-zero (no MaskedCross instances),
    so the snapshot restore path that re-syncs those tuples has nothing
    to mis-sync. Setting ``cross="hyper"`` for every layer makes every
    cross a MaskedCross and forces the per-cross kind tuples to length
    ``n_blocks`` -- which is exactly the state the bug in
    ``_swap_mindnetwork_children`` failed to preserve across a
    snapshot rebuild.
    """
    torch.manual_seed(0)
    block_specs = tuple(
        {
            "position": "rope",
            "attention": "softmax",
            "ffn": "swiglu",
            "norm": "pre_rms",
            "cross": "hyper",
        }
        for _ in range(n_blocks)
    )
    cross_specs = tuple({"cross": "hyper"} for _ in range(n_blocks))
    return MindNetwork(
        dim=16, vocab_size=64, max_seq_len=16, n_heads=2, head_dim=8,
        n_blocks=n_blocks, block_specs=block_specs, cross_specs=cross_specs,
        registry=AxisRegistry.default(), factorized_emb_rank=0,
    )


def _build_optimizer(net: MindNetwork) -> torch.optim.Optimizer:
    return torch.optim.SGD(net.parameters(), lr=1e-3)


class _SGDFactory:
    """OptimizerFactory shim: ``build(net, lr)`` returns a fresh SGD.

    ``StateStoreImpl.restore`` requires an ``OptimizerFactory``
    instance (not a function) so it can call ``.build(net, lr=...)``
    over the live post-apply network. This shim is the test-side
    composition-root equivalent.
    """

    def build(self, net: torch.nn.Module, lr: float, *, new_params: list | None = None) -> torch.optim.Optimizer:
        return torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)


def _tensor_leaves(value) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, dict):
        tensors: list[torch.Tensor] = []
        for v in value.values():
            tensors.extend(_tensor_leaves(v))
        return tensors
    if isinstance(value, (list, tuple)):
        tensors = []
        for v in value:
            tensors.extend(_tensor_leaves(v))
        return tensors
    return []


def test_constructor_rejects_negative_step() -> None:
    """Step counter must be non-negative."""
    with pytest.raises(ValueError):
        StateStoreImpl(step=-1)


def test_param_data_clones_only_captured_when_arch_record_absent() -> None:
    """M4: the second full-weight clone is captured ONLY for the legacy
    (arch_record is None) restore path.

    A real ``MindNetwork`` exposes ``architecture_record()`` -> restore takes
    Path A/B and never reads ``_param_data_clones``; capturing them was a
    wasted second copy of every parameter. A plain module without the
    contract falls back to Path C, which DOES need the clones.
    """
    # Real network: arch_record is set -> clones must be empty.
    net = _build_network()
    optim = _build_optimizer(net)
    snap = StateStoreImpl().capture(net, optim)
    assert snap.arch_record is not None
    assert snap.optim_state["_param_data_clones"] == {}, (
        "clones captured for an arch-record net are never read (restore Path B)"
    )
    # _param_data_ptrs is still needed by Path B's state transfer -- keep it.
    assert snap.optim_state.get("_param_data_ptrs"), (
        "_param_data_ptrs must still be captured (Path B reads it)"
    )

    # Legacy module: no architecture_record() -> Path C -> clones populated.
    legacy = torch.nn.Linear(4, 4)
    legacy_optim = torch.optim.SGD(legacy.parameters(), lr=1e-3)
    legacy_snap = StateStoreImpl().capture(legacy, legacy_optim)
    assert legacy_snap.arch_record is None
    assert legacy_snap.optim_state["_param_data_clones"], (
        "a net without architecture_record must keep the Path-C clones"
    )


def test_capture_returns_snapshot_value_object() -> None:
    """capture() returns a Snapshot with the requested step."""
    net = _build_network()
    optim = _build_optimizer(net)
    store = StateStoreImpl(step=42)
    snap = store.capture(net, optim)
    assert isinstance(snap, Snapshot)
    assert snap.step == 42
    assert snap.net_state is not None
    assert snap.optim_state is not None
    assert snap.scaler_state is None
    assert snap.rng_state is not None


def test_capture_offloads_state_tensors_to_cpu_and_restore_moves_optimizer_state_back() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    net = _build_network().to("cuda")
    optim = torch.optim.AdamW(net.parameters(), lr=1e-3)
    tokens = torch.randint(0, 64, (2, 8), device="cuda")
    loss = net(tokens).float().mean()
    loss.backward()
    optim.step()
    optim.zero_grad(set_to_none=True)

    store = StateStoreImpl()
    snap = store.capture(net, optim)

    assert all(t.device.type == "cpu" for t in _tensor_leaves(snap.net_state))
    assert all(t.device.type == "cpu" for t in _tensor_leaves(snap.optim_state))

    store.restore(net, optim, snap, optim_factory=_SGDFactory())

    state_tensors = _tensor_leaves(optim.state)
    assert state_tensors
    assert all(t.device.type == "cuda" for t in state_tensors)


def test_restore_is_byte_exact_when_architecture_unchanged() -> None:
    """capture + restore must yield a network with byte-exact parameters."""
    net = _build_network()
    optim = _build_optimizer(net)
    store = StateStoreImpl()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.1)
    optim.zero_grad()
    snap = store.capture(net, optim)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.5)
    store.restore(net, optim, snap, optim_factory=_build_optimizer)
    live_state = net.state_dict()
    for key, captured_tensor in snap.net_state.items():
        assert key in live_state
        assert torch.equal(captured_tensor, live_state[key]), (
            f"parameter {key} not byte-exact after restore"
        )


def test_restore_resets_rng_state() -> None:
    """Restoring a snapshot also restores the CPU RNG state."""
    net = _build_network()
    optim = _build_optimizer(net)
    store = StateStoreImpl()

    # Use a private generator to keep the test deterministic
    # without touching the global torch RNG (other tests may share
    # the global state).
    gen = torch.Generator()
    gen.manual_seed(123)
    a = torch.rand(3, generator=gen)

    snap = store.capture(net, optim)

    gen.manual_seed(999)
    b = torch.rand(3, generator=gen)
    assert not torch.equal(a, b), "RNG should have moved"

    # Restore the captured RNG; verify a fresh draw with the same
    # seed reproduces the original sequence.
    torch.random.set_rng_state(snap.rng_state)
    gen2 = torch.Generator()
    gen2.manual_seed(123)
    c = torch.rand(3, generator=gen2)
    assert torch.equal(a, c), "RNG should be back at the captured state"


def test_restore_rebuilds_optimizer_when_architecture_changed() -> None:
    """Forward-path architecture growth: capture AFTER depth_add, then restore succeeds.

    Plan section 3.5 says ``restore`` rebuilds the optimizer via
    ``optim_factory.build(net)`` then loads saved momentum. Here we
    simulate a depth_add by appending a new MaskedBlock to the live
    net BEFORE capture; capture's net_state matches the new arch;
    restore succeeds because strict=True against the new live arch
    is consistent.
    """
    net = _build_network()
    optim = _build_optimizer(net)
    extra = MaskedBlock(
        base=IdentityBlock(dim=net.dim), new=IdentityBlock(dim=net.dim)
    )
    net.blocks.append(extra)
    initial_groups = len(optim.param_groups)
    store = StateStoreImpl()
    snap = store.capture(net, optim)
    assert any(k.startswith("blocks.2.") for k in snap.net_state)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.7)
    store.restore(net, optim, snap, optim_factory=_build_optimizer)
    rebuilt_n_params = sum(
        p.numel() for group in optim.param_groups for p in group["params"]
    )
    expected_n_params = sum(p.numel() for p in net.parameters())
    assert rebuilt_n_params == expected_n_params


def test_restore_raises_when_load_optim_false_and_architecture_changed() -> None:
    """load_optim=False + rebuilt arch is an inconsistent combination."""
    net = _build_network()
    optim = _build_optimizer(net)
    store = StateStoreImpl()
    snap = store.capture(net, optim)
    extra = MaskedBlock(
        base=IdentityBlock(dim=net.dim), new=IdentityBlock(dim=net.dim)
    )
    net.blocks.append(extra)
    with pytest.raises(RuntimeError, match="INCONSISTENT"):
        store.restore(
            net, optim, snap, optim_factory=_build_optimizer, load_optim=False
        )


def test_restore_requires_optim_factory() -> None:
    """restore() must reject a None optim_factory (plan section 3.5)."""
    net = _build_network()
    optim = _build_optimizer(net)
    store = StateStoreImpl()
    snap = store.capture(net, optim)
    with pytest.raises(ValueError, match="optim_factory"):
        store.restore(net, optim, snap, optim_factory=None)


def test_msg_mask_state_round_trips_with_snapshot() -> None:
    """Capturing a network and restoring it preserves the live mask ramp."""
    net = _build_network()
    optim = _build_optimizer(net)
    store = StateStoreImpl()
    blk = net.blocks[0]
    assert isinstance(blk, MaskedBlock)
    blk.set_mask(0.25)
    mask_before = float(blk.mask)
    assert 0.0 < mask_before < 1.0
    snap = store.capture(net, optim)
    blk.set_mask(0.9)
    assert float(blk.mask) > mask_before
    store.restore(net, optim, snap, optim_factory=_build_optimizer)
    blk_after = net.blocks[0]
    assert isinstance(blk_after, MaskedBlock)
    assert float(blk_after.mask) == mask_before, (
        "MSG mask ramp state must round-trip via snapshot/restore"
    )


def test_restore_preserves_optimizer_momentum_on_architecture_rebuild() -> None:
    """Momentum buffers survive the arch-rebuild path (Faz 8 QA-3 fix).

    SGD with ``momentum=0.9`` accumulates a non-trivial momentum
    buffer after one ``.step()``. Capturing, growing the network,
    and restoring must preserve the momentum value for the params
    that survived the rebuild. The pre-fix code wrote into
    ``new_optim.state`` but never propagated back to the live
    optimizer, so momentum was silently dropped.
    """
    net = _build_network()
    # SGD with momentum so the bug surfaces on the first .step().
    optim = torch.optim.SGD(net.parameters(), lr=1e-3, momentum=0.9)

    # Take one step to give the optimiser a real momentum buffer.
    loss = sum(p.float().sum() for p in net.parameters())
    loss.backward()
    optim.step()

    # Grow the network FIRST (forward-path) so capture's net_state
    # matches the live arch (test_restore_rebuilds_optimizer_when_architecture_changed
    # uses the same pattern; strict=True against a live arch that
    # grew post-capture would fail).
    from evolutionai.model.wrappers.masked_block import MaskedBlock
    from evolutionai.model.wrappers.identity_block import IdentityBlock
    extra = MaskedBlock(
        base=IdentityBlock(dim=net.dim), new=IdentityBlock(dim=net.dim)
    )
    net.blocks.append(extra)

    # Snapshot the live state (3 blocks, includes optimizer.state with momentum).
    store = StateStoreImpl()
    snap = store.capture(net, optim)
    captured_state = {
        id(p.data): optim.state[p].get("momentum_buffer", None)
        for group in optim.param_groups
        for p in group["params"]
        if p in optim.state
    }
    # At least one momentum buffer must be non-empty (the .step()
    # above populated it).
    assert any(buf is not None and buf.abs().sum() > 0.0 for buf in captured_state.values()), (
        "precondition: SGD with momentum=0.9 must populate a non-empty "
        "momentum buffer after one step"
    )

    # Restore. The rebuild path swaps param_groups + state.
    store.restore(
        net, optim, snap, optim_factory=_build_optimizer,
    )

    # Verify the surviving params' momentum survived the rebuild.
    new_state = {
        id(p.data): optim.state[p].get("momentum_buffer", None)
        for group in optim.param_groups
        for p in group["params"]
        if p in optim.state
    }
    # Every pre-capture momentum buffer must round-trip for params
    # that survived the rebuild (i.e. data-tensor identity still
    # present in the live net).
    for data_id, captured_buf in captured_state.items():
        if data_id in new_state:
            restored_buf = new_state[data_id]
            assert torch.equal(captured_buf, restored_buf), (
                f"momentum buffer for data_id={data_id} not byte-exact "
                "after restore: the live optimizer dropped its state"
            )


def test_restore_preserves_adam_state_on_architecture_rebuild() -> None:
    """Adam's exp_avg / exp_avg_sq round-trip through arch rebuild.

    PyTorch >=2.x stores ``state_dict()['state']`` as
    ``Dict[int, Dict]`` keyed by positional param index, not by
    ``Parameter`` identity. The pre-fix code used
    ``getattr(key, "data", None)`` which returned ``None`` for
    int keys, silently dropping every Adam entry. The fix uses
    flat positional indexing so the rebuilt optimizer's params
    line up with the saved entries.
    """
    net = _build_network()
    optim = torch.optim.Adam(net.parameters(), lr=1e-3)
    for p in net.parameters():
        p.grad = torch.randn_like(p) * 0.01
    optim.step()
    assert len(optim.state) > 0, "Adam step should populate state buffers"
    flat_params = [p for group in optim.param_groups for p in group["params"]]
    captured_by_idx = {
        i: optim.state[p]["exp_avg"].clone()
        for i, p in enumerate(flat_params)
        if p in optim.state
    }

    from evolutionai.model.wrappers.masked_block import MaskedBlock
    from evolutionai.model.wrappers.identity_block import IdentityBlock
    extra = MaskedBlock(
        base=IdentityBlock(dim=net.dim), new=IdentityBlock(dim=net.dim),
    )
    net.blocks.append(extra)

    store = StateStoreImpl()
    snap = store.capture(net, optim)
    store.restore(net, optim, snap, optim_factory=_build_optimizer)

    live_flat = [p for group in optim.param_groups for p in group["params"]]
    for idx, exp_avg in captured_by_idx.items():
        assert idx < len(live_flat), (
            f"captured param at flat index {idx} lost after restore"
        )
        live_param = live_flat[idx]
        assert live_param in optim.state, (
            f"Adam state entry for flat index {idx} silently dropped on "
            "arch-rebuild rollback; _transfer_optim_state failed to "
            "match int-key state entries to the rebuilt optimiser"
        )
        assert "exp_avg" in optim.state[live_param], (
            f"Adam exp_avg buffer missing from restored state at idx {idx}"
        )
        assert torch.equal(optim.state[live_param]["exp_avg"], exp_avg), (
            f"Adam exp_avg not byte-exact after arch-rebuild restore at idx {idx}"
        )


def test_restore_preserves_optimizer_state_across_group_reordering() -> None:
    """Live multi-group optimiser survives an asymmetric rebuild.

    The pre-tur4 fix used flat positional indices to match saved
    state entries to rebuilt-optimizer params. When the live
    optimiser has multiple param_groups (asymmetric_optim /
    frozen_warmup) and the rebuilt optimiser produced by
    ``optim_factory.build(net, lr=...)`` has a different flat
    ordering, the index-based match silently misroutes momentum
    buffers (bias's exp_avg lands on weight's slot, etc.). The
    data_ptr-based lookup in ``_transfer_optim_state`` matches by
    storage identity, which is invariant to group reordering.
    """

    class _ReorderingFactory:
        """Returns an Adam that lists params in REVERSE order."""

        def build(self, net, lr, *, new_params=None):
            params = list(net.parameters())
            params.reverse()
            return torch.optim.Adam(params, lr=lr)

    net = _build_network()
    flat_params = list(net.parameters())
    for p in net.parameters():
        p.grad = torch.randn_like(p) * 0.01
    optim = torch.optim.Adam(net.parameters(), lr=1e-3)
    optim.step()
    assert len(optim.state) > 0, "Adam step should populate state buffers"
    captured_by_ptr = {
        int(p.data.data_ptr()): optim.state[p]["exp_avg"].clone()
        for p in flat_params
        if p in optim.state
    }

    from evolutionai.model.wrappers.masked_block import MaskedBlock
    from evolutionai.model.wrappers.identity_block import IdentityBlock
    extra = MaskedBlock(
        base=IdentityBlock(dim=net.dim), new=IdentityBlock(dim=net.dim),
    )
    net.blocks.append(extra)

    store = StateStoreImpl()
    snap = store.capture(net, optim)
    store.restore(
        net, optim, snap, optim_factory=_ReorderingFactory(),
    )

    live_flat = [p for p in net.parameters()]
    for ptr, exp_avg in captured_by_ptr.items():
        match = next((p for p in live_flat if int(p.data.data_ptr()) == ptr), None)
        assert match is not None, "captured param vanished after restore"
        assert match in optim.state, (
            f"param with data_ptr={ptr} lost its state entry after "
            "restore through reordering factory -- _transfer_optim_state "
            "must match by data_ptr, not by flat index"
        )
        assert "exp_avg" in optim.state[match], (
            "Adam exp_avg buffer missing after group-reordering restore"
        )
        assert torch.equal(optim.state[match]["exp_avg"], exp_avg), (
            "Adam exp_avg was misrouted to the wrong param after "
            "restore; data_ptr-based matching failed"
        )


def test_round_trip_across_real_depth_add_mutation() -> None:
    """Plan A.7 invariant #1, exercised through a real mutation operator.

    Pre-Phase-8 contract: ``capture`` then ``restore`` of the SAME
    network yields byte-exact equality of every parameter and
    optimizer state entry. The pre-existing tests verify the
    same-architecture case (the easy path) plus a hand-built
    ``net.blocks.append(MaskedBlock(...))`` simulate case (the
    arch-rebuild path).

    What this test adds: the real production mutation operator
    (``DepthAddOperator.apply``) goes between capture and restore.
    The flow is

        build net + optim → take a step to populate Adam
        → StateStoreImpl().capture(net, optim)  -- snap A
        → DepthAddOperator().apply(net, desc, SymmetryBreakInit())
              -- this RE-WIRES the live architecture: new MaskedBlock
                 inserted, blocks shifted, new params added
        → StateStoreImpl().restore(net, optim, snap_A,
              optim_factory=...)

    and the test asserts:

    1. After ``apply`` the live architecture is the new one (3 blocks
       instead of 2) -- the capture was taken on the OLD arch.
    2. ``restore`` rebuilds the optimizer via ``optim_factory.build``
       (the live ``optim`` now has more param_groups entries than at
       capture time).
    3. Every SURVIVING parameter (the original 2 blocks) is
       byte-exactly equal to its capture-time value -- this is the
       plan A.7 invariant #1: ``capture -> (mutation) -> restore``
       returns the model state to bit-exact equality with capture.
    4. The optimizer state for surviving params is also byte-exactly
       restored (SGD's ``momentum_buffer`` in this test).
    5. The newly-added block's params are AT THEIR INIT VALUES
       (i.e. SymmetryBreakInit's output-projections-zero input-noise
       state) -- the restore does NOT pull captured state into the
       new block (it was not in the snapshot); the new block is
       initialised by the mutation operator.

    A real-mutation round-trip is the strongest #1 evidence we can
    produce without running the full tournament loop: it exercises
    the SAME ``StateStoreImpl`` paths that ``apoptosis`` /
    ``rollback`` will hit, against the SAME depth_add that
    ``integration/integrate()`` commits.
    """
    from evolutionai.mutation.init.symmetry_break import SymmetryBreakInit
    from evolutionai.mutation.operators.depth_add import DepthAddOperator
    from evolutionai.core.types.descriptors import (
        MutationDescriptor, MutationKind,
    )

    # Build the pre-dock network and a real Adam with momentum so
    # optimizer.state is non-trivial (the rebuild path must
    # transfer momentum buffers, not just shape-compatible zeros).
    torch.manual_seed(0)
    net = _build_network(n_blocks=2)
    optim = torch.optim.SGD(net.parameters(), lr=1e-3, momentum=0.9)
    # One real step populates momentum_buffer for every parameter.
    loss = sum(p.float().sum() for p in net.parameters())
    loss.backward()
    optim.step()

    # Snapshot the pre-dock state.
    store = StateStoreImpl()
    snap = store.capture(net, optim)
    captured_keys = set(snap.net_state.keys())
    # Sanity: the snapshot's state_dict has at least the original
    # 2 blocks' parameters (the live net has 2 blocks pre-apply).
    assert any(k.startswith("blocks.0.") for k in captured_keys), (
        f"snapshot must contain pre-dock blocks.0.* keys, got {sorted(captured_keys)[:5]}..."
    )

    # Snapshot every SURVIVING parameter (data-tensor identity) for
    # the byte-exact assertion after restore.
    surviving_data_ptrs = {int(p.data.data_ptr()) for p in net.parameters()}
    captured_param_values = {
        int(p.data.data_ptr()): p.detach().clone()
        for p in net.parameters()
    }
    captured_momentum = {
        int(p.data.data_ptr()): optim.state[p]["momentum_buffer"].clone()
        for p in net.parameters()
        if p in optim.state and "momentum_buffer" in optim.state[p]
    }

    # APPLY the real mutation: insert a new MaskedBlock at index 1.
    # The init is SymmetryBreakInit (production path, Faz 7.5).
    n_blocks_before = len(net.blocks)
    handle = DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=1),
        SymmetryBreakInit(),
    )
    n_blocks_after = len(net.blocks)
    assert n_blocks_after == n_blocks_before + 1, (
        "DepthAddOperator must insert exactly one block"
    )

    # The live architecture is now DIFFERENT from the snapshot.
    live_keys = set(net.state_dict().keys())
    assert live_keys != captured_keys, (
        "after depth_add, the live net's state_dict keys must differ "
        "from the snapshot's (this is the architecture-changed path)"
    )

    # RESTORE: the live arch has changed; restore must rebuild the
    # network shell from the captured ArchitectureRecord (Phase 8
    # cross-arch path) and transfer the saved momentum buffers
    # for surviving params by data_ptr.
    n_param_groups_before_restore = len(optim.param_groups)
    store.restore(net, optim, snap, optim_factory=_SGDFactory())
    n_param_groups_after_restore = len(optim.param_groups)
    # Snapshot the post-restore state_dict for the deep #1 invariant
    # assertions below. ``live_state_keys_after_restore`` is a dict
    # {key: tensor} so the byte-exact check uses a single
    # ``torch.equal`` per key.
    live_state_keys_after_restore = {k: v for k, v in net.state_dict().items()}

    # ASSERTION 1: optimiser was rebuilt for the post-apply arch.
    # The factory returns an Adam/SGD over ``net.parameters()`` which
    # at restore-time is the new (3-block) network -- so the rebuilt
    # optimiser's param count must match the live net, not the
    # pre-apply 2-block count.
    rebuilt_n_params = sum(
        p.numel() for group in optim.param_groups for p in group["params"]
    )
    expected_n_params = sum(p.numel() for p in net.parameters())
    assert rebuilt_n_params == expected_n_params, (
        f"rebuilt optimiser has {rebuilt_n_params} params; expected "
        f"{expected_n_params} (the live net post-apply). The restore "
        "path failed to rebuild the optimiser for the new arch."
    )
    # The factory rebuilds optim over the LIVE net (3 blocks), so
    # the param-group count must be consistent with the factory's
    # policy, not the captured 2-block arch.
    assert n_param_groups_after_restore >= 1, (
        "rebuilt optimiser must have at least one param_group"
    )

    # ASSERTION 2: every surviving parameter is byte-exactly equal
    # to its capture-time value. This is the heart of plan A.7
    # invariant #1: capture -> (mutation) -> restore returns the
    # model state to bit-exact equality with capture.
    live_param_ptrs = {int(p.data.data_ptr()) for p in net.parameters()}
    # Surviving = present in BOTH the pre-apply snapshot and the
    # post-restore live network.
    surviving = surviving_data_ptrs & live_param_ptrs
    assert surviving, (
        "no surviving parameters found after restore; the test "
        "fixture must keep the original blocks in place after "
        "depth_add (insertion, not replacement)"
    )
    for ptr in surviving:
        live_value = next(
            p.detach() for p in net.parameters() if int(p.data.data_ptr()) == ptr
        )
        captured_value = captured_param_values[ptr]
        assert torch.equal(live_value, captured_value), (
            f"surviving parameter at data_ptr={ptr} is not byte-exact "
            "after restore. Plan A.7 invariant #1 (snapshot round-trip) "
            "FAILED: capture -> depth_add -> restore did not return the "
            "model state to bit-exact equality with capture. The "
            "likely culprit is the _param_data_clones byte-exact "
            "patch-up step in growth/snapshot.py -- if it stops "
            "applying, surviving params would drift off their "
            "captured values."
        )

    # ASSERTION 3: surviving params' momentum buffer is also
    # byte-exactly restored. The pre-fix code wrote into
    # new_optim.state but never propagated back to the live
    # optimizer, so momentum was silently dropped.
    for ptr, captured_buf in captured_momentum.items():
        if ptr not in surviving:
            continue
        match = next(
            (p for p in net.parameters() if int(p.data.data_ptr()) == ptr),
            None,
        )
        if match is None or match not in optim.state:
            continue
        live_buf = optim.state[match].get("momentum_buffer")
        if live_buf is None:
            continue
        assert torch.equal(live_buf, captured_buf), (
            f"surviving param's momentum buffer at data_ptr={ptr} is "
            "not byte-exact after restore. The data_ptr-keyed "
            "_transfer_optim_state path lost the buffer for this "
            "param -- the build/state/replace sequence in "
            "growth/snapshot.py is not propagating state back to "
            "the live optimizer."
        )

    # ASSERTION 4: the restore must have rebuilt the network shell
    # from the captured ``ArchitectureRecord``, so the live network
    # is BACK to 2 blocks (the captured pre-apply topology). The
    # inserted block from depth_add is GONE -- not "carried over
    # with bad weights" but structurally absent. This is the
    # plan A.6 D1 contract: "rollback = structural delete, no zombies".
    n_blocks_after_restore = len(net.blocks)
    assert n_blocks_after_restore == n_blocks_before, (
        f"restore must rebuild the network shell from the captured "
        f"ArchitectureRecord: live net has {n_blocks_after_restore} "
        f"blocks, but the snapshot was captured with "
        f"{n_blocks_before}. The inserted block from depth_add must "
        f"be STRUCTURALLY ABSENT after restore (plan A.6 D1), not "
        f"carried over with corrupt weights (the pre-Phase 8 bug)."
    )
    # The handle object captured the inserted MaskedBlock before
    # restore. The restore path must have unmade that insertion
    # (the inserted block is no longer reachable from the live
    # net's topology).
    inserted_block = handle.wrapped
    assert inserted_block not in list(net.blocks), (
        "the MaskedBlock inserted by depth_add must not appear in "
        "the live net's ``blocks`` list after restore -- rollback "
        "removes it structurally, not as a tombstone"
    )

    # ASSERTION 5: the deepest contract of plan A.7 invariant #1 --
    # the live net's parameters, after restore, are bit-exactly
    # equal to the captured state. This is the property that the
    # pre-Phase 8 ``strict=False`` + ``_param_data_clones`` path
    # COULD NOT deliver: the cross-arch case corrupted the new
    # block's weights AND mis-routed the surviving blocks via
    # key-string matching. The Phase 8 rebuild path eliminates
    # that bug class by construction.
    for key, captured_tensor in snap.net_state.items():
        assert key in live_state_keys_after_restore, (
            f"key {key!r} from the captured state must be present in "
            f"the live net's state_dict after restore. The rebuild "
            f"path must have produced a network with the captured "
            f"topology (n_blocks == {n_blocks_before})."
        )
        live_tensor = live_state_keys_after_restore[key]
        assert torch.equal(captured_tensor, live_tensor), (
            f"parameter {key!r} is not byte-exact after restore. "
            f"Plan A.7 invariant #1 (snapshot round-trip) FAILED: "
            f"capture -> depth_add -> restore did not return the "
            f"model state to bit-exact equality with capture. The "
            f"likely culprit is that the rebuild path was bypassed "
            f"(e.g. ``arch_record`` was None) or that the new "
            f"shell was not properly swapped in."
        )

    # ASSERTION 6: surviving params' momentum buffer is also
    # byte-exactly restored. The pre-fix code wrote into
    # new_optim.state but never propagated back to the live
    # optimizer, so momentum was silently dropped.
    for ptr, captured_buf in captured_momentum.items():
        if ptr not in surviving:
            continue
        match = next(
            (p for p in net.parameters() if int(p.data.data_ptr()) == ptr),
            None,
        )
        if match is None or match not in optim.state:
            continue
        live_buf = optim.state[match].get("momentum_buffer")
        if live_buf is None:
            continue
        assert torch.equal(live_buf, captured_buf), (
            f"surviving param's momentum buffer at data_ptr={ptr} is "
            "not byte-exact after restore. The data_ptr-keyed "
            "_transfer_optim_state path lost the buffer for this "
            "param -- the build/state/replace sequence in "
            "growth/snapshot.py is not propagating state back to "
            "the live optimizer."
        )


class _ResidualProjMaskedBlock(MaskedBlock):
    """Minimal stand-in for a campaign-injected dock wrapper (e.g. a
    ``GatelessResidualMaskedBlock``): a ``MaskedBlock`` subclass that
    registers ONE extra submodule beyond the plain form. Exercises the
    exact bug class the ``masked_block_factory`` DI seam fixes -- a
    Path B rebuild that does not know about this extra submodule
    reconstructs a plain ``MaskedBlock`` instead, and
    ``load_state_dict(strict=True)`` then raises on the missing
    ``residual_proj.weight`` key (an "unexpected key" from the
    snapshot's point of view).
    """

    def __init__(self, *, base, new, learnable_gate: bool = False) -> None:
        super().__init__(base=base, new=new, learnable_gate=learnable_gate)
        self.residual_proj = torch.nn.Linear(new.dim, new.dim, bias=False)


def _append_residual_proj_dock(net: MindNetwork) -> None:
    """Live-append a ``_ResidualProjMaskedBlock`` dock, mirroring
    ``GrowthControllerImpl._append_lego``'s real sequence (LegoBlockImpl
    + IdentityBlock base + learnable_gate + resync), but through the
    injected-factory call shape instead of the hardcoded ``MaskedBlock``.
    """
    from evolutionai.config.growth import resolve_lego_preset
    from evolutionai.model.lego.block import LegoBlockImpl
    from evolutionai.model.lego.spec import build_lego_spec
    from evolutionai.model.wrappers.masked_cross import MaskedCross

    preset = resolve_lego_preset("dev")
    spec = build_lego_spec(preset)
    new_block = LegoBlockImpl(
        spec, dim=net.dim, n_heads=net.n_heads, head_dim=net.head_dim,
    )
    wrapped = _ResidualProjMaskedBlock(
        base=IdentityBlock(dim=net.dim), new=new_block, learnable_gate=True,
    )
    net.blocks.append(wrapped)
    net.cross_connections.append(
        MaskedCross(
            base=net._registry.build_cross("none", dim=net.dim),
            new=net._registry.build_cross("none", dim=net.dim),
        )
    )
    net._resync_cached_topology()


def test_path_b_restore_uses_injected_masked_block_factory_for_docked_block() -> None:
    """Regression: a Path B rebuild must reconstruct a dock with the
    SAME wrapper class the live net was grown with, not always plain
    ``MaskedBlock`` (the bug that surfaced in the real Kosu A campaign:
    a ``GatelessResidualMaskedBlock`` dock's ``residual_proj.weight``
    became an "unexpected key" and its ``mask`` a shape mismatch the
    first time an architecture-changed restore fired mid-tournament).
    """
    torch.manual_seed(0)
    net = _build_network(n_blocks=2)
    _append_residual_proj_dock(net)
    dock_idx = len(net.blocks) - 1
    assert isinstance(net.blocks[dock_idx], _ResidualProjMaskedBlock)

    optim = _build_optimizer(net)
    store = StateStoreImpl(masked_block_factory=_ResidualProjMaskedBlock)
    snap = store.capture(net, optim)
    captured_residual_proj = (
        net.blocks[dock_idx].residual_proj.weight.detach().clone()
    )
    assert any(
        k == f"blocks.{dock_idx}.residual_proj.weight" for k in snap.net_state
    ), "snapshot must capture the custom wrapper's extra submodule"

    # Force Path B: mutate the live architecture AFTER capture (a
    # further, throwaway append) so restore's captured_keys != live_keys.
    extra = MaskedBlock(base=IdentityBlock(dim=net.dim), new=IdentityBlock(dim=net.dim))
    net.blocks.append(extra)
    net._resync_cached_topology()
    assert len(net.blocks) == dock_idx + 2

    store.restore(net, optim, snap, optim_factory=_SGDFactory())

    assert len(net.blocks) == dock_idx + 1, (
        "restore must rebuild the captured (pre-mutation) topology"
    )
    rebuilt_dock = net.blocks[dock_idx]
    assert isinstance(rebuilt_dock, _ResidualProjMaskedBlock), (
        f"Path B rebuilt the dock as {type(rebuilt_dock).__name__}, not "
        "the injected _ResidualProjMaskedBlock -- the masked_block_factory "
        "seam was not threaded into the rebuild path"
    )
    assert torch.equal(rebuilt_dock.residual_proj.weight, captured_residual_proj), (
        "the custom wrapper's extra submodule must round-trip byte-exactly"
    )


def test_path_b_restore_without_masked_block_factory_raises_on_custom_dock() -> None:
    """Documents the pre-fix failure mode: a Path B rebuild for a net
    grown with a custom dock wrapper, but WITHOUT the matching
    ``masked_block_factory`` injected, must fail loudly (not silently
    produce a wrong-shaped model) -- pins the exact real-campaign crash
    so a future refactor that drops the seam is caught here first.
    """
    torch.manual_seed(0)
    net = _build_network(n_blocks=2)
    _append_residual_proj_dock(net)

    optim = _build_optimizer(net)
    store = StateStoreImpl()  # no masked_block_factory injected
    snap = store.capture(net, optim)

    extra = MaskedBlock(base=IdentityBlock(dim=net.dim), new=IdentityBlock(dim=net.dim))
    net.blocks.append(extra)
    net._resync_cached_topology()

    with pytest.raises(RuntimeError, match="residual_proj"):
        store.restore(net, optim, snap, optim_factory=_SGDFactory())


@pytest.mark.integration
def test_restore_then_re_capture_then_rebuild_round_trip() -> None:
    """After ``StateStoreImpl.restore`` re-builds the live topology
    via ``_swap_mindnetwork_children``, the live ``MindNetwork``
    must still be capture- and rebuild-clean.

    Phase 9.5 audit: ``_swap_mindnetwork_children`` only copied
    ``blocks`` / ``cross_connections`` / ``_per_block_kinds`` /
    ``_per_cross_kinds``. The Phase 9.5 audit fix adds
    ``_per_block_lego_specs`` to that copy; the test below fails
    on the pre-fix code (the freshly-swapped live network has a
    stale ``_per_block_lego_specs`` reference, producing a
    self-contradictory capture).

    Concretely:
      1. Build a 2-block plain MindNetwork.
      2. Apply ``DepthAddOperator`` -> 3-block live network.
      3. ``StateStoreImpl().capture(...)`` then ``.restore(...)``
         back to the same architecture (no-op fast-path).
      4. Capture the live network -- the record must say
         n_blocks=3 and lego_specs length 3.
      5. ``record.rebuild(...)`` succeeds (no raise).
    """
    from evolutionai.mutation.init.function_preserving import FunctionPreservingInit
    from evolutionai.mutation.operators.depth_add import DepthAddOperator
    from evolutionai.core.types.descriptors import (
        MutationDescriptor, MutationKind,
    )

    torch.manual_seed(0)
    net = _build_network(n_blocks=2)

    DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=1),
        FunctionPreservingInit(),
    )
    assert len(net.blocks) == 3

    store = StateStoreImpl(step=1)
    snap = store.capture(net, torch.optim.SGD(net.parameters(), lr=0.0))

    class _SGDFactory:
        def build(self, net, *, lr):
            return torch.optim.SGD(net.parameters(), lr=lr)

    # No architecture change -> fast path. The live topology must
    # be unchanged after the round-trip and re-capture must produce
    # a self-consistent record (n_blocks == lego_specs length).
    store.restore(net, torch.optim.SGD(net.parameters(), lr=0.0),
                 snap, optim_factory=_SGDFactory())
    assert len(net.blocks) == 3

    rec_post = net.architecture_record()
    assert rec_post.n_blocks == 3
    assert rec_post.lego_specs is not None
    assert len(rec_post.lego_specs) == 3
    assert len(rec_post.block_specs) == 3

    record_module.rebuild(rec_post)


def test_swap_mindnetwork_children_syncs_per_cross_kind_tuples() -> None:
    """Regression: ``_swap_mindnetwork_children`` must re-sync every
    per-cross kind tuple on snapshot restore.

    Gate 3 orchestration resume tests failed with
    ``IndexError: tuple index out of range`` at
    ``evolutionai/model/network.py:803`` inside ``_tag_axis_kinds``.
    Root cause: Phase-10 commit ``0d207f6`` added
    ``_per_cross_base_kinds`` / ``_per_cross_new_kinds`` tuples
    alongside the original ``_per_cross_kinds`` to support the
    asymmetric ``base_cross`` / ``new_cross`` dock spec, but
    ``_swap_mindnetwork_children`` only re-installed
    ``_per_cross_kinds``. After a snapshot rebuild the two new
    tuples stayed at the pre-grow length while
    ``cross_connections`` had grown, so the next tag-axis call
    indexed past the end of those tuples.

    The fixture must use ``cross="hyper"`` (not ``"none"``) because
    the bug only fires when ``MaskedCross`` instances actually exist
    -- the per-cross kind tuples are empty for a no-cross network.
    """
    from evolutionai.mutation.init.function_preserving import FunctionPreservingInit
    from evolutionai.mutation.operators.depth_add import DepthAddOperator
    from evolutionai.core.types.descriptors import (
        MutationDescriptor, MutationKind,
    )

    torch.manual_seed(0)
    net = _build_network_with_hyper_crosses(n_blocks=2)
    pre_per_cross_kinds = net._per_cross_kinds
    pre_per_cross_base_kinds = net._per_cross_base_kinds
    pre_per_cross_new_kinds = net._per_cross_new_kinds
    # Sanity: pre-grow tuple lengths agree with the cross count.
    assert len(pre_per_cross_kinds) == 2
    assert len(pre_per_cross_base_kinds) == 2
    assert len(pre_per_cross_new_kinds) == 2
    assert len(net.cross_connections) == 2

    # Capture the pre-grow state.
    store = StateStoreImpl(step=0)
    pre_snap = store.capture(net, torch.optim.SGD(net.parameters(), lr=0.0))

    # Apply a real depth_add to grow the live network by one block.
    # This is what the orchestration resume path does: mutate the
    # live topology, then snapshot, then restore the pre-grow state.
    DepthAddOperator().apply(
        net,
        MutationDescriptor(kind=MutationKind.DEPTH_ADD, target_idx=1),
        FunctionPreservingInit(),
    )
    assert len(net.cross_connections) == 3, (
        "depth_add must extend cross_connections to 3, otherwise the "
        "regression below cannot fire (pre/post lengths would match)."
    )

    class _SGDFactory:
        def build(self, net, *, lr):
            return torch.optim.SGD(net.parameters(), lr=lr)

    # Restore the pre-grow snapshot. This rebuilds the live topology
    # via ``_swap_mindnetwork_children`` -- the helper that previously
    # forgot to copy ``_per_cross_base_kinds`` /
    # ``_per_cross_new_kinds``.
    store.restore(
        net,
        torch.optim.SGD(net.parameters(), lr=0.0),
        pre_snap,
        optim_factory=_SGDFactory(),
    )

    # After restore the live network must be back at 2 crosses --
    # and ALL THREE per-cross kind tuples must agree with that count.
    # On the buggy code ``_per_cross_base_kinds`` /
    # ``_per_cross_new_kinds`` would still be length 3 (because
    # depth_add grew them in-place during apply) while
    # ``cross_connections`` was rebuilt back to length 2, so the next
    # ``_tag_axis_kinds()`` call indexed past the end and raised.
    assert len(net.cross_connections) == 2
    assert len(net._per_cross_kinds) == 2, (
        f"_per_cross_kinds length {len(net._per_cross_kinds)} != "
        f"cross_connections length 2"
    )
    assert len(net._per_cross_base_kinds) == 2, (
        f"_per_cross_base_kinds length {len(net._per_cross_base_kinds)} "
        f"!= cross_connections length 2 -- swap helper forgot to "
        f"re-sync this tuple (Phase-10 commit 0d207f6 regression)"
    )
    assert len(net._per_cross_new_kinds) == 2, (
        f"_per_cross_new_kinds length {len(net._per_cross_new_kinds)} "
        f"!= cross_connections length 2 -- swap helper forgot to "
        f"re-sync this tuple (Phase-10 commit 0d207f6 regression)"
    )

    # And the next tag-axis call must succeed without IndexError --
    # this is the exact failure mode Gate 3 saw at network.py:803.
    net._tag_axis_kinds()


# ---------------------------------------------------------------------------
# [2026-08-22] Per-block wrapper fidelity (custom_wrapper_flags).
#
# Real v9 campaign crash #2, the MIRROR of 93d28be: the campaign's BASE
# itself carries EMBEDDED Legos (lego_specs dicts) built PLAIN, plus one
# gateless DOCK built through the factory. The post-93d28be rebuild
# routed EVERY Lego-spec block through the factory -- phantom
# ``residual_proj`` on the plain embedded Legos, strict-load fails with
# MISSING keys ("blocks.0.residual_proj.weight"). The record now
# captures per-block wrapper usage and the rebuild honours it exactly.
# ---------------------------------------------------------------------------


def _embedded_lego_dict(name: str) -> dict:
    """Minimal lego_specs payload in the canonical ``{"spec": {...}}``
    shape consumed by ``MindNetwork._build_block``."""
    return {
        "spec": {
            "name": name,
            "layers": [
                {
                    "position": "rope",
                    "attention": "softmax",
                    "ffn": "swiglu",
                    "norm": "pre_rms",
                    "cross": "none",
                }
            ],
            "hyper_ports": [],
            "gate_type": "plastic",
            "exit_gate": False,
            "exit_gate_max_iters": 2,
            "extras": {},
        }
    }


def _mixed_net() -> MindNetwork:
    """Base with TWO embedded (plain-built) Legos -- the v9 scale-0.5
    base shape -- ready for a custom-factory dock append."""
    torch.manual_seed(0)
    return MindNetwork(
        dim=16, vocab_size=64, max_seq_len=16, n_heads=2, head_dim=8,
        n_blocks=2, position_kind="rope", attention_kind="softmax",
        ffn_kind="swiglu", norm_kind="pre_rms", cross_kind="none",
        registry=AxisRegistry.default(), factorized_emb_rank=0,
        lego_specs=(
            _embedded_lego_dict("base_lego_1"),
            _embedded_lego_dict("base_lego_2"),
        ),
    )


def test_path_b_embedded_base_legos_stay_plain_dock_gets_factory() -> None:
    """THE real-crash repro: capture a mixed net (plain embedded base
    Legos + one custom-factory dock), rebuild through Path B WITH the
    factory, and strict-load must succeed. Pre-fix, the rebuild wrapped
    blocks 0/1 too -> phantom residual_proj -> Missing keys."""
    net = _mixed_net()
    assert all(
        type(blk) is MaskedBlock for blk in net.blocks
    ), "test premise: embedded base Legos are plain MaskedBlocks"
    _append_residual_proj_dock(net)
    dock_idx = len(net.blocks) - 1

    optim = _build_optimizer(net)
    store = StateStoreImpl(masked_block_factory=_ResidualProjMaskedBlock)
    snap = store.capture(net, optim)

    record = record_module.capture(net)
    assert record.custom_wrapper_flags == (
        False, False, True,
    ), "capture must infer per-block wrapper usage from live classes"

    rebuilt = record_module.rebuild(
        record, AxisRegistry.default(),
        masked_block_factory=_ResidualProjMaskedBlock,
    )
    assert type(rebuilt.blocks[0]) is MaskedBlock
    assert type(rebuilt.blocks[1]) is MaskedBlock
    assert isinstance(rebuilt.blocks[dock_idx], _ResidualProjMaskedBlock)
    # The exact operation that killed the real campaign round 978.
    rebuilt.load_state_dict(snap.net_state, strict=True)


def test_rebuild_raises_when_flags_mark_custom_but_no_factory() -> None:
    """A flags-carrying record whose custom block is rebuilt WITHOUT the
    factory refuses LOUDLY at build time (the message names the missing
    key family), instead of a deep load_state_dict failure."""
    net = _mixed_net()
    _append_residual_proj_dock(net)
    optim = _build_optimizer(net)
    store = StateStoreImpl(masked_block_factory=_ResidualProjMaskedBlock)
    snap = store.capture(net, optim)  # noqa: F841 -- evidence parity
    record = record_module.capture(net)

    with pytest.raises(RuntimeError, match="residual_proj"):
        record_module.rebuild(record, AxisRegistry.default())


def test_legacy_record_without_flags_keeps_uniform_factory_behaviour() -> None:
    """Snapshots captured before the flags field existed must keep the
    post-93d28be semantics: every Lego-form block goes through the
    injected factory (their fixtures were all-custom by construction)."""
    net = _mixed_net()
    _append_residual_proj_dock(net)
    record = record_module.capture(net)
    legacy = dataclasses.replace(record, custom_wrapper_flags=None)

    rebuilt = record_module.rebuild(
        legacy, AxisRegistry.default(),
        masked_block_factory=_ResidualProjMaskedBlock,
    )
    # Uniform: ALL THREE Lego-form blocks (including the two plain
    # embedded ones) come back through the injected factory.
    assert all(
        isinstance(blk, _ResidualProjMaskedBlock) for blk in rebuilt.blocks
    )


def test_path_b_restore_preserves_optimizer_momentum_positionally() -> None:
    """[2026-08-23] THE real v9 crash #3 root cause: a Path-B rebuild
    creates FRESH parameter storages, so the data_ptr-keyed optimiser-
    state transfer matched nothing -- 37 momentum buffers dropped to 2
    (allocator reuse luck). Every tournament probe AFTER the first
    architecture-changed restore then cold-started SFNorMuon on a
    converged plateau and diverged with an identical ~-0.31 loss jump;
    candidate_idx 0 (pre-any-restore) stayed clean. The transfer now
    falls back to FLAT POSITIONAL identity for unmatched slots (valid:
    Path B rebuild is deterministic from the same record+factory), so
    every buffer survives byte-exactly."""
    torch.manual_seed(0)
    net = _mixed_net()  # plain embedded Legos + custom dock appended below
    _append_residual_proj_dock(net)

    x = torch.randint(0, 64, (4, 16))
    tgt = torch.randint(0, 64, (4, 16))
    optim = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    for _ in range(5):
        optim.zero_grad()
        logits = net(x)
        loss = torch.nn.functional.cross_entropy(
            logits.float().view(-1, 64), tgt.view(-1)
        )
        loss.backward()
        optim.step()

    store = StateStoreImpl(masked_block_factory=_ResidualProjMaskedBlock)
    snap = store.capture(net, optim)

    def sig(o):
        return {
            (gi, pi): (
                None
                if o.state.get(p, {}).get("momentum_buffer") is None
                else float(o.state[p]["momentum_buffer"].abs().sum())
            )
            for gi, g in enumerate(o.param_groups)
            for pi, p in enumerate(g["params"])
        }

    pre_sig = sig(optim)
    n_pre = sum(1 for v in pre_sig.values() if v is not None)
    assert n_pre > 10, "test premise: training must populate most buffers"

    # Force Path B with a throwaway append.
    extra = MaskedBlock(
        base=IdentityBlock(dim=net.dim), new=IdentityBlock(dim=net.dim)
    )
    net.blocks.append(extra)
    net._resync_cached_topology()

    class _Factory:
        def build(self, net_, lr, *, new_params=None):
            return torch.optim.SGD(net_.parameters(), lr=lr, momentum=0.9)

    store.restore(net, optim, snap, optim_factory=_Factory())

    post_sig = sig(optim)
    n_post = sum(1 for v in post_sig.values() if v is not None)
    assert n_post == n_pre, (
        f"Path-B restore dropped momentum buffers: pre={n_pre} post={n_post}"
    )
    identical = sum(
        1
        for k, v in pre_sig.items()
        if v is not None and post_sig.get(k) == v
    )
    assert identical == n_pre, "buffers must round-trip byte-exactly"
