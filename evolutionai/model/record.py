"""ArchitectureRecord capture / rebuild helpers (plan section 3.2).

Round-trip invariant: capture -> rebuild -> state_dict strict load must
recover bit-exact weights. The capture path replaces the legacy
``infer_block_shape`` heuristic with explicit per-block specs.

Phase 9a delta (plan section A.1 / A.3):
  ``ArchitectureRecord`` carries a PARALLEL ``lego_specs`` field
  (``tuple[dict | None, ...] | None``) so a heterojen MindNetwork that
  mixes plain ``MaskedBlock`` and ``MaskedBlock(IdentityBlock,
  LegoBlockImpl)`` wrappers round-trips without losing the per-block
  Lego configuration. The pre-Phase-9a ``block_specs`` field is
  intentionally left untouched so existing record-round-trip tests
  remain green (backward-compatible record schema).
"""

from __future__ import annotations

from typing import Any, Callable

from evolutionai.core.types.records import ArchitectureRecord
from evolutionai.model.network import MindNetwork
from evolutionai.model.registry import AxisRegistry
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.model.wrappers.masked_cross import MaskedCross

__all__ = ["capture", "rebuild"]


def _read_axis_kind(axis: Any) -> str:
    """Read the registered kind name from an axis instance.

    Resolution order:
      1. ``axis.kind`` -- the canonical post-construction tag set by the
         MindNetwork build path (T1a convention).
      2. ``axis.kuark_kind`` -- the class-level tag carried by cross
         connection implementations (cross axis family).

    Falls back to raising ``AttributeError`` if neither is present; that
    is a wiring error (the network was built without a kind tag) and is
    not silently coerced.
    """
    kind = getattr(axis, "kind", None)
    if isinstance(kind, str) and kind:
        return kind
    kuark_kind = getattr(axis, "kuark_kind", None)
    if isinstance(kuark_kind, str) and kuark_kind:
        return kuark_kind
    raise AttributeError(
        f"axis instance of type {type(axis).__name__} exposes neither "
        f"'kind' nor 'kuark_kind'; cannot capture architecture record"
    )


def _unwrap_block(block: Any) -> Any:
    """Return the underlying ``Block`` from a wrapped block, if wrapped.

    ``MindNetwork`` may store ``MaskedBlock(Block)`` wrappers in
    ``network.blocks``; the per-axis attributes (``position`` etc.) live
    on the inner ``Block``. The capture path unwraps transparently.
    """
    base = getattr(block, "base", None)
    if base is not None and base is not block:
        return base
    return block


def _read_block_axis_kind(block: Any, axis_name: str) -> str:
    """Read a single axis kind from a block, unwrapping MaskedBlock if needed."""
    # When ``block`` is a MaskedBlock, prefer the wrapper's own
    # ``__getattr__`` proxy first: it forwards axis lookups to
    # ``self.new`` (the Lego / Block carrying the actual axis modules).
    # Falling back to ``_unwrap_block`` would resolve to ``self.base``,
    # which is an ``IdentityBlock`` for Lego-docked wrappers and has
    # no axis attribute (Phase 9a contract: ``MaskedBlock(IdentityBlock,
    # LegoBlockImpl)``).
    if isinstance(block, MaskedBlock):
        axis = getattr(block, axis_name, None)
        if axis is None:
            raise AttributeError(
                f"MaskedBlock of base={type(block.base).__name__} "
                f"new={type(block.new).__name__} has no axis attribute "
                f"{axis_name!r}"
            )
        return _read_axis_kind(axis)
    axis = getattr(block, axis_name, None)
    if axis is None:
        raise AttributeError(
            f"block of type {type(block).__name__} has no axis attribute {axis_name!r}"
        )
    return _read_axis_kind(axis)


def _read_cross_kind(cross: Any) -> str:
    """Read the registered kind name from a cross connection instance.

    Cross connections may live on ``network.cross_connections`` as raw
    ``CrossConnection`` modules (with ``kuark_kind``) or as wrappers
    (with ``kind`` set by MindNetwork). Both forms are supported.
    """
    return _read_axis_kind(cross)


def capture(network: MindNetwork) -> ArchitectureRecord:
    """Capture an ``ArchitectureRecord`` from a network instance.

    Reads each block's axis kinds via the ``kind`` attribute (with a
    ``kuark_kind`` fallback for cross connections). Cross connection
    kinds are captured separately so a future ``MindNetwork`` evolution
    that lifts cross wiring into first-class members can still round-trip
    without touching the per-block spec.

    Deterministic: the same ``MindNetwork`` instance produces equal
    records on repeated capture calls (architecture fields only; weights
    are not part of the record).
    """
    block_specs: list[dict[str, str]] = []
    for block in network.blocks:
        spec = {
            "position": _read_block_axis_kind(block, "position"),
            "attention": _read_block_axis_kind(block, "attention"),
            "ffn": _read_block_axis_kind(block, "ffn"),
            "norm": _read_block_axis_kind(block, "norm"),
            "cross": _read_block_axis_kind(block, "cross"),
        }
        block_specs.append(spec)

    cross_specs: list[dict] = []
    if hasattr(network, "cross_connections"):
        for cross in network.cross_connections:
            if isinstance(cross, MaskedCross):
                base_kind = _read_cross_kind(cross.base)
                new_kind = _read_cross_kind(cross.new)
                mask = float(getattr(cross, "_mask_val", 1.0))
                active_kind = new_kind if mask == 1.0 else base_kind
                cross_specs.append(
                    {
                        "cross": active_kind,
                        "base_cross": base_kind,
                        "new_cross": new_kind,
                        "mask": mask,
                    }
                )
            else:
                cross_specs.append({"cross": _read_cross_kind(cross)})
    else:
        for block in network.blocks:
            cross_specs.append({"cross": _read_block_axis_kind(block, "cross")})

    lego_specs_field = getattr(network, "_per_block_lego_specs", None)
    lego_specs_captured: tuple[dict | None, ...] | None
    if lego_specs_field is None:
        lego_specs_captured = None
    else:
        lego_specs_captured = tuple(lego_specs_field)

    return ArchitectureRecord(
        n_blocks=len(network.blocks),
        block_specs=tuple(block_specs),
        cross_specs=tuple(cross_specs),
        dim=int(network.dim),
        vocab_size=int(network.vocab_size),
        max_seq_len=int(network.max_seq_len),
        n_heads=int(network.n_heads),
        head_dim=int(network.head_dim),
        factorized_emb_rank=int(network.factorized_emb_rank),
        qk_norm=bool(getattr(network, "qk_norm", False)),
        ffn_mult=int(getattr(network, "ffn_mult", 4)),
        lego_specs=lego_specs_captured,
        # `[2026-08-22]` Per-block wrapper fidelity, inferred from the
        # LIVE classes: any block whose exact type differs from plain
        # ``MaskedBlock`` was built through an injected factory (a
        # campaign's dock wrapper). Class-identity is the generic,
        # state-shape-agnostic signal -- any wrapper that changes the
        # state_dict keys is by construction not plain ``MaskedBlock``.
        custom_wrapper_flags=tuple(
            type(block) is not MaskedBlock for block in network.blocks
        ),
    )


def _build_network_from_record(
    record: ArchitectureRecord,
    registry: AxisRegistry,
    masked_block_factory: Callable[..., Any] | None = None,
) -> MindNetwork:
    """Build a fresh ``MindNetwork`` from a captured record.

    Construction goes through ``MindNetwork`` directly because the
    composition-root ``ModelBuilder`` is owned by a parallel delegate
    (T1b). Once ModelBuilder exposes a ``from_record`` style entry point,
    this helper delegates to it.

    The captured ``block_specs`` tuple is forwarded verbatim to
    ``MindNetwork`` so a mixed-kind architecture (e.g. ``[softmax, mamba]``)
    round-trips per-block. The legacy single-triplet fallback (which
    silently coerced every block to the first spec and broke
    heterogeneous architectures) is intentionally removed.

    ``masked_block_factory``: same DI seam as ``MindNetwork.__init__`` /
    ``GrowthControllerImpl`` -- ``None`` (the default) resolves to the
    real ``MaskedBlock``. A caller whose live net grew a Lego dock with
    a custom wrapper (e.g. a campaign's ``GatelessResidualMaskedBlock``)
    must pass the SAME factory here so the rebuilt shell's state_dict
    keys match the captured snapshot's.

    ``record.custom_wrapper_flags`` (2026-08-22): when present, the
    rebuild routes EXACTLY the flagged blocks through the factory --
    a base's embedded Legos stay plain even though they carry Lego
    specs. ``None`` keeps the legacy uniform behaviour for old
    snapshots.
    """
    return MindNetwork(
        dim=record.dim,
        vocab_size=record.vocab_size,
        max_seq_len=record.max_seq_len,
        n_heads=record.n_heads,
        head_dim=record.head_dim,
        block_specs=tuple(record.block_specs),
        cross_specs=tuple(record.cross_specs),
        registry=registry,
        factorized_emb_rank=record.factorized_emb_rank,
        qk_norm=bool(getattr(record, "qk_norm", False)),
        ffn_mult=int(getattr(record, "ffn_mult", 4)),
        lego_specs=record.lego_specs,
        masked_block_factory=masked_block_factory,
        per_block_custom_wrapper=getattr(
            record, "custom_wrapper_flags", None
        ),
    )


def rebuild(
    record: ArchitectureRecord,
    registry: AxisRegistry | None = None,
    masked_block_factory: Callable[..., Any] | None = None,
) -> MindNetwork:
    """Rebuild a network shell from an ``ArchitectureRecord``.

    The returned network has the same architecture as the captured one
    (same block kinds, same cross kinds, same dims). Weights are
    randomly initialised -- the caller is responsible for restoring them
    via ``load_state_dict(original.state_dict(), strict=True)`` (the
    round-trip invariant of plan section 5.0 #6).

    ``registry`` defaults to ``AxisRegistry.default()``. A custom
    registry (e.g., with additional kinds registered for experiments)
    may be supplied; the network construction only resolves the kinds
    present in ``record.block_specs`` / ``record.cross_specs``, so a
    registry with extra kinds works transparently as long as every kind
    referenced by the record is registered.

    ``masked_block_factory``: forwarded verbatim to ``MindNetwork`` --
    see ``_build_network_from_record``'s docstring. ``None`` (the
    default) is byte-identical to the pre-seam behaviour.
    """
    if registry is None:
        registry = AxisRegistry.default()
    return _build_network_from_record(
        record, registry, masked_block_factory=masked_block_factory
    )
