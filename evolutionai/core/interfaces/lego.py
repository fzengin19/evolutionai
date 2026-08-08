"""Lego contracts for the building-block growth lane (plan section A.1).

A Lego is a multi-layer sub-network that can be docked into a frozen
base (MindNetwork) at runtime via the existing Mask-Scaled Gating (MSG,
plan section 3.4) wrapper. The contracts in this module define what a
valid Lego LOOKS LIKE — its specification, its forward signature, its
"function-preserving at dock time" guarantee, and the boundary between
the frozen base and the trainable island (the parameters that the
upper-level training loop is allowed to update while the rest of the
network is frozen).

Scope:
- ``LegoSpec``: a frozen, immutable description of a Lego type.
- ``LegoBlock``: the abstract base class for a docked Lego. Subclasses
  live in ``model/lego/`` (Phase 9a scope: ``LegoBlockImpl`` stacks
  pre-built Blocks; Phase 9b adds the DockingGate residual coupling).
- ``DockingGate``: the abstract epigenetic coupling. Phase 9b provides
  ``StaticHyperGate`` (frozen parameters, never trainable) and
  ``PlasticHyperGate`` (learnable, can be crystallised at the end of a
  probe to lock the gates — addresses the §A.6 D3 "plato = LR iki yerde"
  risk).

Invariants that subclasses MUST honour (and that the test suite
enforces):
- ``trainable_island`` returns ONLY the Lego-internal parameters
  AND, for a ``plastic`` gate, the gate's own parameters. For a
  ``static`` gate the gate parameters are excluded (they are
  ``requires_grad=False``). The base / IdentityBlock parameters are
  NEVER in the island (they are frozen during a probe). An empty
  island is a wiring error.
- A freshly-constructed ``LegoBlock`` wrapped in a ``MaskedBlock`` with
  base = ``IdentityBlock`` must produce a byte-exact passthrough at
  mask = 0 (plan invariant #2, depth_add insertion machine proof at
  evolutionai/mutation/operators/depth_add.py:79-81). The acceptance
  criterion is the byte-exact forward on a real ``MindNetwork``
  (Phase 9a test B), not a self-reported boolean.
- ``forward(x, base_taps)`` consumes the captured base hidden states at
  the indices listed in ``spec.hyper_ports``. Subclasses that do not
  use a hyper-coupling still accept ``base_taps`` (it is part of the
  contract) and ignore them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal

from torch import Tensor
import torch.nn as nn

__all__ = ["LegoSpec", "LegoBlock", "DockingGate", "GATE_PLASTIC", "GATE_STATIC"]

GATE_PLASTIC: Literal["plastic"] = "plastic"
GATE_STATIC: Literal["static"] = "static"
GATE_TYPES: frozenset[str] = frozenset({GATE_PLASTIC, GATE_STATIC})


@dataclass(frozen=True)
class LegoSpec:
    """Frozen description of a Lego TYPE (plan section A.1).

    A Lego is a multi-layer sub-network with a fixed topology (number
    of inner layers, axis kind triplet per layer) and a hyper-coupling
    pattern (which base hidden states the Lego reads from).

    Attributes:
        name: Stable identifier (``"A_seq"``, ``"B_ctx"``,
            ``"C_hybrid"``); used as the preset key in
            ``config/growth.py``.
        layers: One ``KuarkConfig``-shaped dict per inner layer. The
            concrete layers are produced by the wiring layer from these
            dicts; the spec itself is just the typed recipe.
        hyper_ports: Indices into the captured base hidden states the
            Lego reads from. Empty tuple = no hyper-coupling (the
            canonical passthrough Lego). The order matters: it is the
            order the ``base_taps`` sequence is sliced by
            ``LegoBlock.forward``. Phase 9b enforces ``port < dock_idx``
            at forward time (a future port cannot be read before it is
            computed).
        gate_type: ``"plastic"`` (default) for a learnable
            ``DockingGate`` whose parameters live in the trainable
            island; ``"static"`` for a frozen gate whose parameters
            stay out of the island. The gate is wired in Phase 9b;
            ``hyper_ports=()`` makes the gate a no-op regardless of
            ``gate_type``.
        exit_gate: Whether the Lego runs a bounded gated recurrence
            (Phase 9c). The recurrence re-applies the inner stack
            ``exit_gate_max_iters - 1`` extra times and blends each
            next-pass hidden into the running hidden via a learned
            scalar (zero-initialised, so init-time output is exactly
            one inner pass = function-preserving). This is a
            fixed-iteration gated recurrence, NOT ACT/ponder-style
            dynamic halting; the iteration count is the static
            ``exit_gate_max_iters`` field.
        exit_gate_max_iters: Number of inner-stack passes inside the
            Lego when ``exit_gate=True``. ``1`` disables the loop
            (single pass; equivalent to ``exit_gate=False``);
            ``2`` (default) means one extra pass. Lives in the
            serialised payload so the recurrence configuration
            round-trips with the rest of the Lego spec.
        extras: Catch-all for axis-specific inner knobs (e.g. inner
            ``dim``, inner ``n_heads``) that do not belong to the
            five-axis triplet.
    """

    name: str
    layers: tuple[dict, ...]
    hyper_ports: tuple[int, ...] = field(default_factory=tuple)
    gate_type: str = GATE_PLASTIC
    exit_gate: bool = False
    exit_gate_max_iters: int = 2
    extras: dict[str, int | float | str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("LegoSpec.name must be a non-empty string")
        if not self.layers:
            raise ValueError(
                f"LegoSpec({self.name!r}) must carry at least one inner layer"
            )
        if self.gate_type not in GATE_TYPES:
            raise ValueError(
                f"LegoSpec({self.name!r}) gate_type must be one of "
                f"{sorted(GATE_TYPES)}; got {self.gate_type!r}"
            )
        if self.exit_gate_max_iters < 1:
            raise ValueError(
                f"LegoSpec({self.name!r}) exit_gate_max_iters must be "
                f">= 1; got {self.exit_gate_max_iters}"
            )


class LegoBlock(nn.Module, ABC):
    """Abstract base for a docked Lego (plan section A.1).

    A ``LegoBlock`` is a multi-layer sub-network wrapped in a
    ``MaskedBlock`` so it can dock into a frozen base without
    disturbing the base's output at insertion time. The forward
    signature accepts the captured base hidden states at
    ``spec.hyper_ports`` so a hyper-coupled Lego can attend to base
    context. Passthrough Legos ignore them.

    Subclasses MUST:
      - keep all trainable parameters INSIDE the ``LegoBlock``
        (not under a child MaskedBlock / IdentityBlock), so
        ``trainable_island`` can return them in isolation.
      - not carry a docking field in this phase (Phase 9a explicitly
        defers it to 9b); ``DockingGate`` is defined in this module
        for forward-compatibility, but ``LegoBlock`` is decoupled.
      - implement ``forward(x, base_taps)`` such that ``x`` and each
        element of ``base_taps`` carry the same dtype / device and a
        consistent trailing-dim contract (typically ``dim``). Phase 9a
        accepts only the passthrough / multi-block stacked form; richer
        couplings land in 9b.

    Subclasses SHOULD NOT:
      - mutate their own ``spec`` (it is frozen).
      - rely on the parent ``MaskedBlock``'s mask; the wrapper owns the
        blending and the Lego just computes its raw output.
    """

    spec: LegoSpec
    inner: nn.ModuleList

    @abstractmethod
    def forward(self, x: Tensor, base_taps: Sequence[Tensor] = ()) -> Tensor:
        """Compute the Lego's raw output (pre-MSG blend).

        ``x`` is the current hidden state at the dock position;
        ``base_taps`` is the captured base hidden states at
        ``spec.hyper_ports`` (in that order; empty if no hyper-coupling).
        The output must have the same trailing-dim as ``x``.

        ``base_taps`` defaults to ``()`` so the contract is callable as
        ``lego_block(x)`` in isolation AND as ``MaskedBlock.forward(x)
        -> self.new(x)`` from the parent wrapper. ``MaskedBlock`` does
        not propagate ``base_taps`` (it is the Phase 9b hyper-coupling
        carrier), so the parameter is optional here.
        """

    @abstractmethod
    def insert_is_function_preserving(self) -> bool:
        """Report whether the Lego is function-preserving at dock time.

        Acceptance criterion for Phase 9a is the byte-exact forward on
        a real ``MindNetwork`` (test B), NOT this boolean. This method
        exists for the upper-level ``GrowthController`` to short-circuit
        obviously-wrong Legos before scheduling a probe. Phase 9a
        subclasses MUST compute this from the live state (mask == 0 AND
        base is an identity passthrough) rather than hard-code ``True``.
        """

    @property
    @abstractmethod
    def trainable_island(self) -> Iterator[nn.Parameter]:
        """Yield the parameters the upper-level training loop may update.

        MUST yield only the Lego-internal parameters. The base /
        ``IdentityBlock`` parameters are frozen during a probe and must
        NOT appear here. An empty iterator is a wiring error and is
        asserted against in tests.
        """


class DockingGate(nn.Module, ABC):
    """Epigenetic coupling between a docked Lego and the frozen base.

    A ``DockingGate`` consumes the captured base hidden states at the
    Lego's ``hyper_ports`` and produces a residual signal added to the
    Lego's inner-stack output. Concrete implementations:

      - ``StaticHyperGate``: ``requires_grad=False`` everywhere; its
        parameters are NEVER in ``trainable_island``. Used for fixed
        inductive biases (e.g. a frozen convolution residual).
      - ``PlasticHyperGate``: ``requires_grad=True`` everywhere; its
        parameters ARE in ``trainable_island``. ``crystallize()`` flips
        every parameter to ``requires_grad=False`` and records the
        crystallised state in a buffer so it survives
        ``state_dict()`` round-trips.

    Both implementations MUST zero-initialise their parameters so the
    gate's init-time output is exactly zero for any input — this is
    how a freshly-docked Lego is byte-exact no-op against the frozen
    base.

    Attributes:
        dim: Output / hidden dim. The gate's projection maps
            ``n_ports * dim`` → ``dim``.
        n_ports: Number of base taps consumed (``len(hyper_ports)``).

    Subclasses MUST:
      - zero-initialise all parameters in ``__init__`` (init-time
        output = 0).
      - define ``forward(base_taps) -> Tensor`` returning a tensor
        with shape ``[batch, seq, dim]``.
      - define ``crystallize()`` that flips every parameter's
        ``requires_grad`` to ``False`` AND records ``is_crystallized``
        in a registered buffer so the flag survives
        ``state_dict()`` round-trips.
    """

    dim: int
    n_ports: int
    is_crystallized: bool

    @abstractmethod
    def forward(self, base_taps: Sequence[Tensor]) -> Tensor:
        """Compute the coupling signal from the captured base taps."""

    @abstractmethod
    def crystallize(self) -> None:
        """Lock the gates so further training does not perturb them.

        Flips every parameter's ``requires_grad`` to ``False`` and
        records ``is_crystallized=True`` in a registered buffer so the
        state survives ``state_dict()`` round-trips (test F).
        """