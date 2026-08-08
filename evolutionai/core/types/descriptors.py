"""Mutation descriptors and handles — value-objects that replace string dispatch."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch.nn as nn


class MutationKind(StrEnum):
    """Enum replacing `"depth_add:3"`-style strings.

    Phase 9.5b removed the dead operators (``atom_swap``,
    ``micro``, ``duplicate``, ``depth_remove``, ``depth_explorer``,
    ``width_grow``, ``topology``) along with their operator
    implementations. ``DEPTH_ADD`` is the only surviving kind --
    it backs the Lego / Insert-Lego paradigm (plan §A.1 + Phase 9a).
    """

    DEPTH_ADD = "depth_add"


@dataclass(frozen=True)
class MutationDescriptor:
    """A typed mutation specification (plan §3.3).

    Replaces the legacy `"depth_add:3"` string dispatch. Frozen = immutable.
    """

    kind: MutationKind
    target_idx: int | None = None
    params: dict[str, str | int | float | bool] = field(default_factory=dict)


@dataclass(frozen=True)
class TransitionRewire:
    """Surgical instruction for mixed-dim transitions (plan §3.3 §3.4).

    T_in / T_out / T_final describe where linear transitions must be
    inserted between blocks of differing widths during depth_add.
    """

    needs_t_in: bool = False
    needs_t_out: bool = False
    in_dim: int | None = None
    out_dim: int | None = None


@dataclass
class MutationHandle:
    """Mutable carrier of state between `apply` and `absorb` (plan §3.3).

    Carries the wrapped module + surgical rewire metadata. NOT frozen
    because the wrapped nn.Module is itself mutable. ``extra`` is an
    operator-specific carrier slot (e.g. ``depth_remove`` stashes the
    removed block + cross + their ``_per_*_kinds`` entries so
    ``absorb`` can rebuild the slot on rollback without a separate
    descriptor).

    Use ``extras()`` to read ``extra`` as a typed ``dict[str, Any]``
    — it returns ``self.extra`` unchanged but removes the need for
    ``cast(dict[str, Any], handle.extra)`` at every operator call
    site. Idempotency guards inside ``absorb`` also stash a private
    ``_absorbed`` flag here.
    """

    wrapped: nn.Module  # type: ignore[type-arg]
    target_idx: int
    op: MutationKind
    transition_rewire: TransitionRewire | None = None
    removes_slot: bool = False
    needs_optim_transfer: bool = False
    extra: dict[str, object] = field(default_factory=dict)

    def extras(self) -> dict[str, object]:
        """Return the operator-specific ``extra`` carrier dict."""
        return self.extra
