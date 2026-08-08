"""Concrete DockingGate implementations (Phase 9b, plan section A.1).

Two flavours of the same residual-coupling contract:

  - ``StaticHyperGate``: zero-initialised Linear projection with
    ``requires_grad=False`` on every parameter. The gate's output is
    always the zero tensor regardless of the input (because W=0); its
    parameters are NEVER in ``trainable_island``. Used for fixed
    inductive biases that should ride along with a docked Lego
    without ever learning.

  - ``PlasticHyperGate``: zero-initialised Linear projection with
    ``requires_grad=True`` on every parameter. Its parameters ARE
    in ``trainable_island``. ``crystallize()`` flips every parameter
    to ``requires_grad=False`` and records ``is_crystallized=True``
    in a registered buffer so the flag survives ``state_dict()``
    round-trips (test F).

Both implementations MUST zero-initialise ``proj.weight`` so that the
init-time output is exactly zero for any input. This is how a
freshly-docked Lego is byte-exact no-op against the frozen base: the
``LegoBlockImpl.forward`` residual ``out = inner_stack(x) + gate_out``
collapses to ``inner_stack(x)`` at construction time.

The gate ignores ``base_taps`` ordering beyond flattening: it
concatenates the taps along the trailing dim and projects
``n_ports * dim -> dim``. The dock-position-bound check
(``port < dock_idx``) lives in ``MindNetwork.forward`` (not here);
the gate trusts whatever the network hands it.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from evolutionai.core.interfaces.lego import (
    DockingGate,
    GATE_PLASTIC,
    GATE_STATIC,
)

__all__ = ["StaticHyperGate", "PlasticHyperGate"]


def _zero_init_(linear: nn.Linear) -> None:
    """Zero-initialise a Linear layer's weight (no bias by default).

    Sets ``weight`` to exactly zero so ``forward(input) == 0`` for any
    input. ``bias`` is left as-is (the gate has no bias to keep the
    zero-output invariant clean).
    """
    with torch.no_grad():
        linear.weight.zero_()


class StaticHyperGate(DockingGate):
    """Frozen DockingGate: parameters are never trainable.

    Init-time output is the zero tensor (W=0). The gate is registered
    on a docked Lego but its parameters NEVER enter the trainable
    island (they are ``requires_grad=False``).
    """

    is_crystallized: bool  # always True for static (a static gate is
    # conceptually already crystallised)

    def __init__(self, dim: int, n_ports: int) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"StaticHyperGate dim must be positive; got {dim}")
        if n_ports < 0:
            raise ValueError(f"StaticHyperGate n_ports must be >= 0; got {n_ports}")
        self.dim = int(dim)
        self.n_ports = int(n_ports)
        if n_ports == 0:
            self.proj = nn.Linear(dim, dim, bias=False)
        else:
            self.proj = nn.Linear(n_ports * dim, dim, bias=False)
        _zero_init_(self.proj)
        for p in self.proj.parameters():
            p.requires_grad_(False)
        # A static gate is, by definition, already crystallised. The
        # flag lives in a buffer so it survives ``state_dict()`` and
        # so the check is uniform across gate types.
        self.register_buffer(
            "is_crystallized", torch.ones((), dtype=torch.bool)
        )

    def forward(self, base_taps: Sequence[Tensor]) -> Tensor:
        """Project the flattened base taps to ``dim``.

        Returns the zero tensor when ``n_ports == 0`` (no-op coupling).
        """
        if self.n_ports == 0:
            return torch.zeros(
                base_taps[0].shape[0] if base_taps else 1,
                base_taps[0].shape[1] if base_taps else 1,
                self.dim,
                device=self.proj.weight.device,
                dtype=self.proj.weight.dtype,
            )
        flat = torch.cat([t for t in base_taps], dim=-1)
        return self.proj(flat)

    def crystallize(self) -> None:
        """No-op for a static gate (it is already crystallised)."""
        for p in self.proj.parameters():
            p.requires_grad_(False)
        self.is_crystallized.fill_(True)


class PlasticHyperGate(DockingGate):
    """Learnable DockingGate: parameters are in ``trainable_island``.

    Init-time output is the zero tensor (W=0). After ``crystallize()``
    the parameters flip to ``requires_grad=False`` and the
    ``is_crystallized`` flag is set, surviving ``state_dict()``.
    """

    def __init__(self, dim: int, n_ports: int) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"PlasticHyperGate dim must be positive; got {dim}")
        if n_ports < 0:
            raise ValueError(f"PlasticHyperGate n_ports must be >= 0; got {n_ports}")
        self.dim = int(dim)
        self.n_ports = int(n_ports)
        if n_ports == 0:
            self.proj = nn.Linear(dim, dim, bias=False)
        else:
            self.proj = nn.Linear(n_ports * dim, dim, bias=False)
        _zero_init_(self.proj)
        # Plastic: default ``requires_grad=True``. A crystallise step
        # later may flip it to False; that path goes through
        # ``crystallize()``.
        for p in self.proj.parameters():
            p.requires_grad_(True)
        self.register_buffer(
            "is_crystallized", torch.zeros((), dtype=torch.bool)
        )

    def forward(self, base_taps: Sequence[Tensor]) -> Tensor:
        """Project the flattened base taps to ``dim``.

        Returns the zero tensor when ``n_ports == 0`` (no-op coupling,
        same contract as ``StaticHyperGate``).
        """
        if self.n_ports == 0:
            return torch.zeros(
                base_taps[0].shape[0] if base_taps else 1,
                base_taps[0].shape[1] if base_taps else 1,
                self.dim,
                device=self.proj.weight.device,
                dtype=self.proj.weight.dtype,
            )
        flat = torch.cat([t for t in base_taps], dim=-1)
        return self.proj(flat)

    def crystallize(self) -> None:
        """Lock the gates so further training does not perturb them.

        Flips every parameter's ``requires_grad`` to ``False`` and
        sets the ``is_crystallized`` buffer so the flag survives
        ``state_dict()`` round-trips.
        """
        for p in self.proj.parameters():
            p.requires_grad_(False)
        self.is_crystallized.fill_(True)