"""DEPTH_ADD mutation operator (plan section 3.3).

Inserts a freshly-built ``MaskedBlock`` (plus a parallel ``MaskedCross``)
at ``target_idx`` in the network. The new block is wrapped in
``MaskedBlock`` and initialised with ``FunctionPreservingInit`` so its
mask starts at ``0.0`` and it contributes zero residual until an
integration strategy actively ramps the mask.

The wrapped network forward is therefore bit-exact identical to the
pre-insertion pass when the mask stays at zero, which is the function-
preservation contract (plan §5.0 invariant #2).
"""

from __future__ import annotations

from typing import cast

from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.mutation import InitStrategy, MutationOperator
from evolutionai.core.types.descriptors import (
    MutationDescriptor,
    MutationHandle,
    MutationKind,
)
from evolutionai.model.block import Block
from evolutionai.model.wrappers.masked_block import MaskedBlock
from evolutionai.model.wrappers.masked_cross import MaskedCross
from evolutionai.mutation.base import legal_block_indices, resolve_target_idx

__all__ = ["DepthAddOperator"]


class DepthAddOperator(MutationOperator):
    """Insert a new block + cross at ``target_idx`` with mask=0 init."""

    kind = MutationKind.DEPTH_ADD

    def enumerate(self, net: Network) -> list[MutationDescriptor]:
        """Yield one descriptor per legal insertion index."""
        return [
            MutationDescriptor(kind=self.kind, target_idx=idx)
            for idx in legal_block_indices(net)
        ]

    def apply(
        self,
        net: Network,
        desc: MutationDescriptor,
        init: InitStrategy,
    ) -> MutationHandle:
        """Build the new block, initialise it, and insert it into the live network."""
        if desc.kind != self.kind:
            raise ValueError(
                f"DepthAddOperator cannot apply a {desc.kind!r} descriptor"
            )
        target_idx = resolve_target_idx(net, desc)

        per_block_kinds = cast(tuple[tuple[str, str, str, str, str], ...], net._per_block_kinds)
        if per_block_kinds:
            ref_kinds = per_block_kinds[0]
        else:
            raise RuntimeError("MindNetwork has no per_block_kinds; cannot clone configuration")

        new_block_core = Block(
            dim=cast(int, net.dim),
            n_heads=cast(int, net.n_heads),
            head_dim=cast(int, net.head_dim),
            position=ref_kinds[0],
            attention=ref_kinds[1],
            ffn=ref_kinds[2],
            norm=ref_kinds[3],
            cross=ref_kinds[4],
            registry=getattr(net, "_registry", None),
        )
        # MSG (plan §3.4): for depth_add the base is an IdentityBlock so
        # mask=0 ⇒ output = base(x) = x (passthrough); mask=1 ⇒ output = new.
        # init.init runs against the MaskedBlock so the new subtree gets
        # function-preserving weights.
        from evolutionai.model.wrappers.identity_block import IdentityBlock
        identity_base = IdentityBlock(dim=cast(int, net.dim))
        new_block = MaskedBlock(base=identity_base, new=new_block_core)
        init.init(new_block, context=None)

        per_cross_kinds = cast(tuple[str, ...], net._per_cross_kinds)
        if per_cross_kinds:
            cross_kind_value = per_cross_kinds[0]
        else:
            cross_kind_value = cast(str, net.cross_kind)
        registry = getattr(net, "_registry", None)
        if registry is None:
            from evolutionai.model.registry import AxisRegistry

            registry = AxisRegistry.default()
        new_cross_core = registry.build_cross(cross_kind_value, dim=cast(int, net.dim))
        # MSG: cross base = no-op (cross_kind=none core), new = target cross.
        new_cross = MaskedCross(
            base=registry.build_cross("none", dim=cast(int, net.dim)),
            new=new_cross_core,
        )
        if hasattr(new_cross, "set_mask"):
            new_cross.set_mask(0.0)

        net.blocks.insert(target_idx, new_block)
        net.cross_connections.insert(target_idx, new_cross)

        new_per_block_kinds = list(per_block_kinds)
        new_per_block_kinds.insert(target_idx, ref_kinds)
        net._per_block_kinds = tuple(new_per_block_kinds)  # type: ignore[assignment]

        new_per_cross_kinds = list(per_cross_kinds)
        new_per_cross_kinds.insert(target_idx, cross_kind_value)
        net._per_cross_kinds = tuple(new_per_cross_kinds)  # type: ignore[assignment]
        per_cross_base_kinds = list(
            getattr(net, "_per_cross_base_kinds", per_cross_kinds)
        )
        per_cross_new_kinds = list(
            getattr(net, "_per_cross_new_kinds", per_cross_kinds)
        )
        per_cross_base_kinds.insert(target_idx, "none")
        per_cross_new_kinds.insert(target_idx, cross_kind_value)
        net._per_cross_base_kinds = tuple(per_cross_base_kinds)  # type: ignore[assignment]
        net._per_cross_new_kinds = tuple(per_cross_new_kinds)  # type: ignore[assignment]

        net._tag_axis_kinds()  # type: ignore[operator]

        if hasattr(net, "_resync_cached_topology"):
            net._resync_cached_topology()
        net.realign_transitions()

        return MutationHandle(
            wrapped=new_block,
            target_idx=target_idx,
            op=self.kind,
            transition_rewire=None,
            removes_slot=False,
            needs_optim_transfer=True,
        )

    def absorb(self, net: Network, handle: MutationHandle) -> None:
        """DEPTH_ADD is absorbed at apply-time; this is a no-op for symmetry."""
        if handle.op != self.kind:
            raise ValueError(
                f"DepthAddOperator.absorb received {handle.op!r} handle"
            )
        return None

    def cost_estimate(self, net: Network, desc: MutationDescriptor) -> float:
        """Cost is proportional to the parameter count of the inserted block."""
        return float(sum(p.numel() for p in net.blocks[0].parameters()))
