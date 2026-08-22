"""StateStore concrete implementation (plan section 3.5, A.2 Phase 8).

Captures a network + optimizer + (optional) GradScaler + (optional) RNG
state into a ``Snapshot`` value-object, and restores the live state
byte-exactly. Used by the evolution layer for tournament rollback
(apoptosis) and integration commit/rollback.

MSG-aware: because every ``MaskedBlock`` / ``MaskedCross`` overrides
``_load_from_state_dict`` to restore the ``_mask_val`` Python
attribute from its ``mask`` buffer, capturing the model's
``state_dict()`` is sufficient to round-trip the live ramp state of
every active probe. No separate mask-state carrier is needed.

Architecture-rebuild contract (plan section 3.5 / invariant #1):
  When the live architecture has changed (e.g. a depth_add committed),
  ``restore`` MUST rebuild the optimizer via
  ``optim_factory.build(net, lr=...)`` and then load the saved
  momentum / variance state. Passing ``load_optim=False`` together
  with a rebuilt architecture is INCONSISTENT and raises
  ``RuntimeError`` -- that path cannot silently produce a
  half-restored model.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any, Callable

import torch

from evolutionai.core.interfaces.optimizer import OptimizerFactory
from evolutionai.core.interfaces.snapshot import StateStore
from evolutionai.core.types.records import Snapshot


def _warn(msg: str) -> None:
    """Module-local warning emitter so the snapshot
    module does not depend on ``evolutionai.training.loop._warn``
    (different layer; avoided to keep the import graph
    one-directional).
    """
    warnings.warn(msg, stacklevel=2)


__all__ = ["StateStoreImpl"]


def _clone_state_to_cpu(value):
    """Deep-clone a state payload while moving tensors to CPU."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {copy.deepcopy(k): _clone_state_to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_state_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_state_to_cpu(v) for v in value)
    return copy.deepcopy(value)


def _move_state_to_device(value, device: torch.device):
    """Move tensor leaves in an optimizer state payload to ``device``."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move_state_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_move_state_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_move_state_to_device(v, device) for v in value)
    return value


def _fallback_optimizer_device(optim: torch.optim.Optimizer) -> torch.device:
    for group in optim.param_groups:
        for p in group.get("params", []):
            device = getattr(p, "device", None)
            if device is not None:
                return device
    return torch.device("cpu")


def _move_optimizer_state_to_param_devices(optim: torch.optim.Optimizer) -> None:
    """Place each optimizer state entry on its live parameter's device."""
    fallback = _fallback_optimizer_device(optim)
    for param, entry in list(optim.state.items()):
        device = getattr(param, "device", fallback)
        optim.state[param] = _move_state_to_device(entry, device)


class StateStoreImpl(StateStore):
    """Byte-exact model + optimizer + scaler + RNG capture / restore.

    Args:
        step: a monotonically increasing step counter associated with the
            captured snapshot. ``capture`` stamps it on the returned
            ``Snapshot``; ``restore`` does not advance it (the live
            loop owns the step counter).
        masked_block_factory: DI seam threaded into the Path B
            architecture-rebuild (``_rebuild_live_network_in_place`` ->
            ``model/record.py:rebuild``). ``None`` (the default)
            resolves to the real ``MaskedBlock`` -- byte-identical to
            the pre-seam behaviour. A caller whose live net grows Lego
            docks with a custom wrapper (e.g. a campaign's injected
            ``GatelessResidualMaskedBlock``, same shape as
            ``GrowthControllerImpl``'s ``masked_block_factory``) MUST
            pass the same factory here, or an architecture-changed
            restore (a rollback / tournament probe-revert after the
            live topology diverges from the snapshot's) rebuilds the
            shell with the WRONG wrapper class and
            ``load_state_dict(strict=True)`` raises on the missing /
            unexpected keys.
    """

    def __init__(
        self,
        step: int = 0,
        masked_block_factory: Callable[..., Any] | None = None,
    ) -> None:
        if step < 0:
            raise ValueError(f"StateStoreImpl step must be >= 0; got {step}")
        self._step = int(step)
        self._masked_block_factory = masked_block_factory

    def capture(
        self,
        net: torch.nn.Module,
        optim: torch.optim.Optimizer,
        scaler: object | None = None,
    ) -> Snapshot:
        """Return a deep-cloned ``Snapshot`` of the live state.

        Tensor payloads are cloned onto CPU so subsequent live updates
        do not mutate the captured state and the snapshot does not keep
        a second device-resident copy of the model / optimizer. GradScaler
        state is saved via ``scaler.state_dict()`` (or ``None`` if no
        scaler). RNG state is captured from
        ``torch.random.get_rng_state()`` (CPU generator only -- CUDA RNG
        is split per-device and not included; callers that need CUDA-RNG
        rollback must capture and restore per-device state separately).
        """
        net_state = _clone_state_to_cpu(net.state_dict())
        # Capture the live architecture (plan section 3.2, A.6 D1).
        # ``restore`` uses this to rebuild the network shell from
        # scratch when the live arch has been mutated (depth_add,
        # etc.) -- the key-shift / index-collision class of bugs
        # becomes impossible by construction because the rebuild
        # produces the captured topology bit-exactly, with the
        # inserted block simply absent (plan A.6 D1: "rollback =
        # structural delete, no zombies").
        arch_record = _safe_capture_architecture(net)
        optim_state = _clone_state_to_cpu(optim.state_dict())
        # Capture each param's data-tensor ``data_ptr`` in flat
        # ``optim.param_groups`` iteration order. The rebuilt
        # optimiser (built fresh by ``optim_factory.build(net, ...)``
        # after an architecture change) has the same per-param
        # ``data_ptr`` for surviving parameters, so ``_transfer_optim_state``
        # can match saved entries to live params across any group
        # reordering the factory may impose. Without this map, the
        # fallback to flat positional indices silently misroutes
        # momentum buffers when the live and rebuilt optimisers
        # differ in their ``param_groups`` structure (asymmetric_optim
        # / frozen_warmup).
        param_data_ptrs: list[int] = []
        for group in optim.param_groups:
            for p in group.get("params", []):
                data = getattr(p, "data", p)
                ptr = data.data_ptr() if hasattr(data, "data_ptr") else id(data)
                param_data_ptrs.append(int(ptr))
        optim_state["_param_data_ptrs"] = param_data_ptrs
        # Also snapshot the live param data tensors themselves
        # (cloned) so the restore path can byte-exactly restore
        # surviving parameters even when the live network has been
        # structurally altered (e.g. ``depth_add(target_idx=0)``
        # shifts surviving blocks to new indices and ``load_state_dict``
        # key matching misroutes their values).
        #
        # M4: these clones are consumed ONLY by restore Path C
        # (``arch_record is None`` -- the pre-Phase-8 backward-compat
        # fallback). When ``arch_record`` is set (every real
        # ``MindNetwork``), restore takes Path A/B and never reads the
        # clones -- so building them was a full second copy of every
        # parameter, captured every snapshot, never used. Gate the clone
        # on the same condition that selects Path C.
        net_param_clones: dict[int, torch.Tensor] = {}
        if arch_record is None:
            for group in optim.param_groups:
                for p in group.get("params", []):
                    data = getattr(p, "data", p)
                    ptr = data.data_ptr() if hasattr(data, "data_ptr") else id(data)
                    if ptr not in net_param_clones:
                        net_param_clones[ptr] = data.detach().cpu().clone()
        optim_state["_param_data_clones"] = net_param_clones
        scaler_state = _clone_state_to_cpu(scaler.state_dict()) if scaler is not None else None
        rng_state = copy.deepcopy(torch.random.get_rng_state())
        return Snapshot(
            step=self._step,
            net_state=net_state,
            optim_state=optim_state,
            scaler_state=scaler_state,
            rng_state=rng_state,
            arch_record=arch_record,
        )

    def restore(
        self,
        net: torch.nn.Module,
        optim: torch.optim.Optimizer,
        snap: Snapshot,
        scaler: object | None = None,
        *,
        optim_factory: OptimizerFactory,
        load_optim: bool = True,
    ) -> None:
        """Roll the live state back to ``snap``.

        Plan section 3.5 invariant #1, Phase 8 fix: when the live
        architecture has changed (e.g. ``depth_add`` committed), the
        restore path REBUILDS the network shell from the captured
        ``ArchitectureRecord`` (``snap.arch_record``) before loading
        weights. The new shell has the captured topology bit-exactly,
        with the inserted block simply absent (plan A.6 D1: "rollback
        = structural delete, no zombies"). This eliminates the
        index-shift / key-collision class of bugs that the previous
        ``load_state_dict(strict=False)`` + ``_param_data_clones``
        patch path could not fix: surviving blocks no longer need to
        be re-routed by string key because the rebuild placed them at
        the same indices the captured state expects.

        Three restore paths, picked by snapshot content + arch
        diff:

        A. Same architecture (``captured_keys == live_keys``):
           ``load_state_dict(strict=True)`` + ``optim.load_state_dict``.
           Done.
        B. Architecture changed AND ``snap.arch_record`` is set:
           rebuild live ``net`` shell from the captured record (in-
           place children swap), then ``load_state_dict(strict=True)``,
           then rebuild the optimiser from the fresh shell and
           transfer saved momentum buffers by ``data_ptr()`` lookup.
        C. Architecture changed AND ``snap.arch_record is None``
           (older snapshot predates Phase 8): fallback to the
           pre-Phase-8 path (``strict=False`` + ``_param_data_clones``
           patch-up). The user must upgrade their snapshotting path
           to capture the architecture record; this branch is
           backward-compat only.

        Passing ``load_optim=False`` together with a mismatched
        architecture raises ``RuntimeError``: that combination would
        produce a model whose parameters exist but whose optimiser
        has stale state, which is a footgun not a valid use-case.
        """
        if optim_factory is None:
            raise ValueError(
                "StateStoreImpl.restore requires optim_factory (plan section 3.5: "
                "the rebuild path must rebuild the optimizer from the new "
                "architecture before loading saved momentum)"
            )

        # Restore the RNG first so any side-effects (e.g. weight init
        # in the rebuilt optimizer) see a deterministic starting RNG.
        if snap.rng_state is not None:
            torch.random.set_rng_state(snap.rng_state)

        # Load the captured model state into the live network. The
        # MaskedBlock._load_from_state_dict hook restores _mask_val
        # from the captured mask buffer, so probe ramp state
        # round-trips automatically.
        live_state = net.state_dict()
        captured_keys = set(snap.net_state.keys())
        live_keys = set(live_state.keys())
        arch_changed = captured_keys != live_keys

        if not load_optim and arch_changed:
            raise RuntimeError(
                "StateStoreImpl.restore: load_optim=False combined with a "
                "rebuilt architecture is INCONSISTENT (plan section 3.5). "
                "Either set load_optim=True and let the rebuild path run, "
                "or pre-construct the matching optimizer yourself."
            )

        if not arch_changed:
            net.load_state_dict(snap.net_state, strict=True)
            try:
                optim.load_state_dict(snap.optim_state)
            except ValueError:
                # Same architecture but the live optimiser's
                # param_groups no longer match the captured structure
                # -- the trainable window (SPEC T3/T4) drops the
                # frozen prefix from the groups after capture, and
                # torch refuses a structural mismatch. Rebuild from
                # the restored net and transfer the saved state (the
                # path-B machinery) instead of failing the rollback;
                # the caller re-applies the window afterwards.
                new_optim = optim_factory.build(  # type: ignore[attr-defined]
                    net,
                    lr=optim.defaults.get("lr", 0.0),
                )
                if load_optim:
                    _transfer_optim_state(new_optim, snap.optim_state)
                optim.param_groups = new_optim.param_groups
                optim.state = new_optim.state
                optim.defaults = new_optim.defaults
            _move_optimizer_state_to_param_devices(optim)
        elif snap.arch_record is not None:
            # Path B: rebuild the live shell from the captured
            # ArchitectureRecord. The new shell has the captured
            # topology bit-exactly; we then load the captured state
            # strictly (key-for-key match by construction).
            _rebuild_live_network_in_place(
                net, snap.arch_record,
                masked_block_factory=self._masked_block_factory,
            )
            net.load_state_dict(snap.net_state, strict=True)
            new_optim = optim_factory.build(net, lr=optim.defaults.get("lr", 0.0))  # type: ignore[attr-defined]
            if load_optim:
                _transfer_optim_state(new_optim, snap.optim_state)
            optim.param_groups = new_optim.param_groups
            optim.state = new_optim.state
            optim.defaults = new_optim.defaults
            _move_optimizer_state_to_param_devices(optim)
        else:
            # Path C: backward-compat fallback for snapshots captured
            # before Phase 8 added ``arch_record``. ``strict=False`` +
            # ``_param_data_clones`` data_ptr patch-up -- the
            # pre-Phase-8 best-effort, retained only for upgrade
            # compatibility.
            new_optim = optim_factory.build(net, lr=optim.defaults.get("lr", 0.0))  # type: ignore[attr-defined]
            if load_optim:
                _transfer_optim_state(new_optim, snap.optim_state)
            net.load_state_dict(snap.net_state, strict=False)
            saved_param_clones: dict[int, torch.Tensor] = snap.optim_state.get(
                "_param_data_clones",
                {},
            )
            if saved_param_clones:
                for group in optim.param_groups:
                    for p in group.get("params", []):
                        data = getattr(p, "data", p)
                        ptr = data.data_ptr() if hasattr(data, "data_ptr") else id(data)
                        if ptr in saved_param_clones:
                            data.copy_(saved_param_clones[ptr])
            optim.param_groups = new_optim.param_groups
            optim.state = new_optim.state
            optim.defaults = new_optim.defaults
            _move_optimizer_state_to_param_devices(optim)

        if scaler is not None and snap.scaler_state is not None:
            scaler.load_state_dict(snap.scaler_state)


def _transfer_optim_state(
    new_optim: torch.optim.Optimizer,
    saved_state: dict,
) -> None:
    """Copy saved momentum / variance into ``new_optim`` from ``saved_state``.

    Matching strategy: data-tensor ``data_ptr()`` is the primary key,
    positional index is the fallback. PyTorch >=2.x stores
    ``state_dict()['state']`` as ``Dict[int, Dict]`` keyed by the
    flat index of the param in ``optim.param_groups`` iteration
    order. Flat index alone is fragile when the live optimizer has
    multiple param groups (asymmetric_optim / frozen_warmup) and the
    rebuilt optimiser produced by ``optim_factory.build(net, lr=...)``
    has a different flat ordering -- the entry would land on the
    wrong param.

    Each saved entry's data tensors (``exp_avg``, ``exp_avg_sq``,
    ``momentum_buffer``, etc.) share storage with the captured
    Parameter's data tensor (deepcopy of a state-dict preserves
    storage identity). Looking up ``entry['exp_avg'].data_ptr()``
    against the rebuilt optimiser's ``param.data.data_ptr()`` is
    robust across group-reordering and across int-key vs
    Parameter-key state dict formats.

    The snapshot stores ``_param_data_ptrs[i]`` alongside the state
    dict at capture time so the rebuild doesn't need to re-derive
    the order from ``optim.param_groups``.
    """
    if "state" not in saved_state:
        return

    new_flat_params: list[torch.Tensor] = [
        p for group in new_optim.param_groups for p in group.get("params", [])
    ]
    saved_ptrs: list[int] | None = saved_state.get("_param_data_ptrs")

    if saved_ptrs:
        ptr_to_entry: dict[int, tuple[int, dict]] = {}
        for idx, entry in saved_state["state"].items():
            try:
                pos = int(idx)
            except (TypeError, ValueError):
                continue
            if 0 <= pos < len(saved_ptrs):
                ptr_to_entry[saved_ptrs[pos]] = (pos, entry)
        # `[2026-08-23 fix]` A Path-B rebuild constructs FRESH parameter
        # storages, so captured ``data_ptr``s can never match the rebuilt
        # optimizer's params -- ptr-matching alone dropped every momentum
        # buffer (real v9 campaign: 37 -> 2 surviving buffers; every
        # tournament probe after the first architecture-changed restore
        # then cold-started SFNorMuon on a plateau-converged model and
        # diverged with an identical ~-0.31 loss jump). Fallback for
        # unmatched slots: FLAT POSITIONAL identity. Valid because a
        # Path-B rebuild is deterministic from the SAME ArchitectureRecord
        # through the SAME factory, so the rebuilt optimizer's flat param
        # order equals the captured order. Each saved slot is consumable
        # once (ptr matches win over positional); the trailing-dim guard
        # below still rejects genuinely stale entries.
        positional_fallback = len(saved_ptrs) == len(new_flat_params)
        consumed_positions: set[int] = set()
        for flat_idx, p in enumerate(new_flat_params):
            data = getattr(p, "data", p)
            ptr = data.data_ptr() if hasattr(data, "data_ptr") else id(data)
            entry = None
            hit = ptr_to_entry.get(ptr)
            if hit is not None:
                pos, entry = hit
                consumed_positions.add(pos)
            elif positional_fallback:
                pos_entry = saved_state["state"].get(flat_idx)
                if pos_entry is None:
                    continue
                entry = pos_entry
            else:
                continue
            if entry is None:
                continue
            # 11d Stage 2 shape guard: schedule-free
            # optimizers (SFNorMuon) carry broadcast state
            # buffers whose shape is NOT identical to the
            # live ``p.data.shape`` but is still compatible:
            #   ``s``: scalar shape ``()``
            #   ``v`` (2D path): row-broadcast shape ``(1, n)``
            #   ``v`` (1D path): shape ``(n,)``
            # A guard that drops anything not exactly equal
            # to ``data.shape`` would silently wipe the
            # per-param scalars + broadcast rows, leaving
            # ``new_optim.state[p]`` empty -- the next
            # ``optimizer.step()`` would then re-initialise
            # the state on the CPU first (the wiring builds
            # ``session.net`` on CPU before ``.to(device)``)
            # and the live autograd graph on ``cuda:0`` would
            # raise ``Expected all tensors to be on the same
            # device, but found at least two devices,
            # cuda:0 and cpu!``.
            #
            # The correct guard rejects ONLY entries whose
            # trailing dim disagrees with the live param's
            # trailing dim (i.e. genuine staleness from a
            # different model shape). Broadcast rows
            # ``(1, n)`` and scalars ``()`` are accepted.
            pruned_entry: dict = {}
            for k, v in entry.items():
                if (
                    isinstance(v, torch.Tensor)
                    and hasattr(v, "shape")
                    and v.ndim > 0
                    and data.ndim > 0
                    and v.shape[-1] != data.shape[-1]
                ):
                    _warn(
                        f"StateStoreImpl.restore: skipping "
                        f"state[{k!r}] for param ptr={ptr} "
                        f"-- trailing-dim mismatch "
                        f"(saved={tuple(v.shape)}, "
                        f"live={tuple(data.shape)}); "
                        f"the saved snapshot is from a "
                        f"different model shape."
                    )
                    continue
                pruned_entry[k] = v
            new_optim.state[p] = pruned_entry
    else:
        for key, entry in saved_state["state"].items():
            try:
                idx = int(key)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < len(new_flat_params):
                new_optim.state[new_flat_params[idx]] = entry


def _safe_capture_architecture(net: torch.nn.Module) -> object | None:
    """Capture an ``ArchitectureRecord`` from ``net`` if its type supports it.

    Returns ``None`` for networks that do not expose the
    ``architecture_record()`` contract (legacy test fixtures, ad-hoc
    submodules). The restore path detects this and falls back to
    ``strict=False`` + ``_param_data_clones`` data-ptr patch-up
    (the pre-Phase 8 best-effort).
    """
    method = getattr(net, "architecture_record", None)
    if not callable(method):
        return None
    try:
        return method()
    except Exception:  # noqa: BLE001 -- capture path must not break
        return None


def _rebuild_live_network_in_place(
    net: torch.nn.Module,
    record: object,
    masked_block_factory: Callable[..., Any] | None = None,
) -> None:
    """Replace ``net``'s sub-modules in place with a fresh shell from ``record``.

    The caller (StateStoreImpl.restore) already holds a Python
    reference to ``net``; we cannot reassign the local variable, so
    we mutate ``net``'s ``blocks``, ``cross_connections`` and
    internal ``_per_*_kinds`` attributes in place. The new children
    are produced by ``model.record.rebuild(record)``, which goes
    through ``MindNetwork.__init__`` with the captured block_specs
    and cross_specs -- the result has the captured topology
    bit-exactly (same block kinds, same dims, same number of
    blocks). The MaskedBlock ``__getattr__`` proxy problem
    documented in the round-trip test is gone by construction:
    every new block has its own base (IdentityBlock or Block) and
    its own new branch, with no key collision against the
    captured state because the inserted block is simply absent.

    ``masked_block_factory`` is forwarded verbatim to
    ``model.record.rebuild`` -- ``None`` (the default) is
    byte-identical to the pre-seam behaviour (plain ``MaskedBlock``);
    a caller whose live net used an injected wrapper for its dock
    MUST pass the same factory or the rebuilt shell's state_dict
    keys disagree with the captured snapshot's.

    We delegate the actual children-swap to ``_swap_mindnetwork_children``
    so the MindNetwork-specific field names stay in one place.
    """
    from evolutionai.model.record import rebuild as record_rebuild

    new_shell = record_rebuild(  # type: ignore[arg-type]
        record, masked_block_factory=masked_block_factory,
    )
    _swap_mindnetwork_children(net, new_shell)


def _swap_mindnetwork_children(
    live_net: torch.nn.Module,
    new_shell: torch.nn.Module,
) -> None:
    """In-place swap of MindNetwork-specific children.

    The captured network is a ``MindNetwork`` instance; the live
    ``net`` parameter passed to ``restore`` is the same Python
    object as the caller's reference (we cannot reassign it). The
    rebuild produces a fresh ``MindNetwork`` shell that we discard
    after copying its sub-modules into the live instance:

    - ``live_net.blocks = new_shell.blocks`` -- block topology.
    - ``live_net.cross_connections = new_shell.cross_connections`` -- cross.
    - ``live_net._per_block_kinds = new_shell._per_block_kinds`` -- per-block kind tags.
    - ``live_net._per_cross_kinds = new_shell._per_cross_kinds`` -- per-cross kind tags.

    After the swap we re-run ``_tag_axis_kinds()`` and
    ``realign_transitions()`` so internal invariants are re-established
    on the live instance. Any other MindNetwork top-level field
    (e.g. embed / lm_head / final_transition) is left untouched:
    those were not affected by depth_add, and the live instance
    keeps the same top-level module structure as the captured one
    (same dim, same vocab_size, etc.).
    """
    # Mutate in place. The Python ``live_net`` reference held by
    # the caller is now the new topology.
    live_net.blocks = new_shell.blocks
    live_net.cross_connections = new_shell.cross_connections
    live_net._per_block_kinds = new_shell._per_block_kinds
    live_net._per_cross_kinds = new_shell._per_cross_kinds
    # Phase-10 refactor (commit 0d207f6) added per-cross base/new kind
    # tuples alongside the original ``_per_cross_kinds``. ``_tag_axis_kinds``
    # indexes ``_per_cross_base_kinds`` / ``_per_cross_new_kinds`` by the
    # post-grow ``cross_connections`` position; without re-syncing them
    # here the tuples keep the pre-grow length and the next tag call
    # raises ``IndexError`` (observed in Gate 3 orchestration resume tests).
    live_net._per_cross_base_kinds = new_shell._per_cross_base_kinds
    live_net._per_cross_new_kinds = new_shell._per_cross_new_kinds
    if hasattr(new_shell, "_per_block_lego_specs"):
        live_net._per_block_lego_specs = new_shell._per_block_lego_specs
    # ``n_blocks`` / ``n_layers`` cache must also be resynced --
    # the new shell has the captured (pre-grow) topology, so the
    # live count must drop back to the pre-grow count. Without
    # this, record.capture after restore would emit a record
    # whose ``n_blocks`` disagrees with ``len(net.blocks)``
    # (Phase 9.5 audit invariant).
    live_net.n_blocks = int(new_shell.n_blocks)
    live_net.n_layers = int(new_shell.n_layers)
    # Re-establish internal invariants.
    if hasattr(live_net, "_tag_axis_kinds"):
        live_net._tag_axis_kinds()
    if hasattr(live_net, "realign_transitions"):
        live_net.realign_transitions()
