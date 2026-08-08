"""Shared helpers for concrete mutation operators (plan section 3.3).

Every concrete operator descends from ``MutationOperator`` defined in
``evolutionai.core.interfaces.mutation`` (the contract lives in core;
this module only carries the small parse/enumerate utilities that
every operator reuses — e.g. resolving ``target_idx`` from a
``MutationDescriptor`` against the current network's block list).
"""

from __future__ import annotations

from evolutionai.core.interfaces.model import Network
from evolutionai.core.interfaces.mutation import MutationOperator
from evolutionai.core.types.descriptors import MutationDescriptor, MutationKind

__all__ = [
    "MutationOperator",
    "legal_block_indices",
    "resolve_target_idx",
]


def legal_block_indices(net: Network) -> list[int]:
    """Return the insertion-or-removal indices that respect network structure.

    ``depth_add`` may insert at any index in ``[0, len(blocks)]``; removal
    may target any index in ``[0, len(blocks))``. Operators that only
    insert take the same set; operators that only remove subtract one.
    """
    return list(range(len(net.blocks) + 1))


def resolve_target_idx(net: Network, desc: MutationDescriptor) -> int:
    """Resolve ``desc.target_idx`` to a concrete valid index.

    Raises ``ValueError`` if the descriptor's target is missing or out of
    bounds for the supplied network — operators should call this at the
    top of ``enumerate`` / ``apply`` so misconfigured descriptors fail
    loudly instead of silently dropping the request.
    """
    if desc.target_idx is None:
        raise ValueError(
            f"{desc.kind!r} descriptor requires a target_idx; got descriptor {desc!r}"
        )
    legal = legal_block_indices(net)
    if desc.target_idx not in legal:
        raise ValueError(
            f"{desc.kind!r} descriptor target_idx={desc.target_idx} outside legal set {legal}"
        )
    return int(desc.target_idx)
