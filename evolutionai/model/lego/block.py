"""LegoBlockImpl -- concrete Lego that stacks pre-built Blocks (Phase 9a, Phase 9b).

The Phase 9a concrete Lego wraps a stack of ``Block`` modules built
from the Lego's inner layer axis dicts and runs them sequentially on
the input hidden state.

Phase 9b adds the residual DockingGate coupling. The Lego's forward
returns ``inner_stack(x) + gate(base_taps)`` when ``hyper_ports != ()``;
when ``hyper_ports == ()`` the gate is a no-op and the forward collapses
to the inner stack only. The gate is chosen by ``spec.gate_type``
(``"plastic"`` or ``"static"``); both flavours zero-initialise their
projection so init-time output is exactly zero for any input — the
fresh dock is byte-exact no-op against the frozen base.

``trainable_island`` is split by gate type:

  - ``plastic``: yields Lego-internal parameters AND the gate's
    parameters (they are ``requires_grad=True``).
  - ``static``: yields ONLY Lego-internal parameters; the gate's
    parameters are excluded (they are ``requires_grad=False``).

The ``hyper_ports`` boundary check (``port < dock_idx``) lives in
``MindNetwork.forward``, not here. The Lego trusts whatever the
network hands it but does verify ``len(base_taps) == len(hyper_ports)``
and per-tap trailing-dim == ``self.dim`` as a defensive measure.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import torch.nn as nn
from torch import Tensor

from evolutionai.core.interfaces.lego import (
    GATE_PLASTIC,
    GATE_STATIC,
    GATE_TYPES,
    LegoBlock,
    LegoSpec,
)
from evolutionai.model.block import Block
from evolutionai.model.lego.docking import PlasticHyperGate, StaticHyperGate
from evolutionai.model.lego.exit_gate import ExitGate
from evolutionai.model.registry import AxisRegistry

__all__ = ["LegoBlockImpl"]


def _build_gate(spec: LegoSpec, dim: int) -> nn.Module:
    """Construct the DockingGate appropriate for ``spec.gate_type``.

    Returns a ``StaticHyperGate`` or ``PlasticHyperGate``. Both
    zero-initialise their projection so init-time output is the zero
    tensor for any input. ``hyper_ports=()`` is handled by the gate
    itself (no-op coupling regardless of gate_type).
    """
    if spec.gate_type not in GATE_TYPES:
        raise ValueError(
            f"unknown gate_type {spec.gate_type!r}; must be one of "
            f"{sorted(GATE_TYPES)}"
        )
    if spec.gate_type == GATE_PLASTIC:
        return PlasticHyperGate(dim=dim, n_ports=len(spec.hyper_ports))
    return StaticHyperGate(dim=dim, n_ports=len(spec.hyper_ports))


class LegoBlockImpl(LegoBlock):
    """Phase 9a/9b concrete Lego: a stack of pre-built ``Block`` modules + DockingGate."""

    def __init__(
        self,
        spec: LegoSpec,
        *,
        dim: int,
        n_heads: int,
        head_dim: int,
        registry: AxisRegistry | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self._registry = registry if registry is not None else AxisRegistry.default()

        self.inner = nn.ModuleList(
            [
                Block(
                    dim=self.dim,
                    n_heads=self.n_heads,
                    head_dim=self.head_dim,
                    position=layer["position"],
                    attention=layer["attention"],
                    ffn=layer["ffn"],
                    norm=layer["norm"],
                    cross=layer["cross"],
                    hidden_dim=self._ffn_hidden_dim(layer),
                    registry=self._registry,
                )
                for layer in spec.layers
            ]
        )
        # Phase 9b: the Lego's DockingGate lives on the Lego itself
        # (NOT on a wrapping coordinator — 9b's design choice). It is
        # always constructed even when ``hyper_ports == ()`` so
        # ``trainable_island`` has a stable attribute to introspect;
        # the gate is a no-op in that case.
        self.gate = _build_gate(spec, dim=self.dim)

        # Phase 9c: the Lego's ExitGate is built unconditionally so
        # the ``self.exit`` submodule name is stable across every
        # Lego (the StateStoreImpl restore path uses ``_modules``
        # names to land ``state_dict`` entries; a missing submodule
        # would turn into an "unexpected key" error on strict load
        # when the captured snapshot was created with
        # ``exit_gate=True``). When ``exit_gate=False`` we still
        # register the submodule but with ``max_iters=1`` so its
        # forward collapses to a single pass with zero extra
        # parameters (the alpha tensor has shape ``(0,)``).
        self.exit = ExitGate(
            dim=self.dim,
            max_iters=int(spec.exit_gate_max_iters if spec.exit_gate else 1),
        )

    def _ffn_hidden_dim(self, layer: dict) -> int | None:
        """FFN hidden width for one inner layer. Reads ``ffn_hidden_mult`` from the
        per-layer dict first, then the spec-wide ``extras``; absent -> ``None`` ->
        ``Block``'s default ``4*dim``. This keeps every existing spec/preset (which
        carries no ``ffn_hidden_mult``) byte-identical."""
        mult = layer.get("ffn_hidden_mult")
        if mult is None:
            mult = self.spec.extras.get("ffn_hidden_mult")
        if mult is None:
            return None
        return int(self.dim * float(mult))

    def forward(self, x: Tensor, base_taps: Sequence[Tensor] = ()) -> Tensor:
        """Run the inner Block stack; optionally recur; add hyper residual.

        ``base_taps`` defaults to ``()`` so the contract is callable as
        ``lego_block(x)`` in isolation AND as ``MaskedBlock.forward(x,
        base_taps) -> self.new(x, base_taps)`` from the parent wrapper.

        Phase 9c ordering:

          1. ``h = inner_stack(x)`` (one pass; or
             ``self.exit.run(inner_stack, x)`` for the recurrence).
          2. ``h = h + self.gate(base_taps)`` (hyper residual,
             ONCE, OUTSIDE the recurrence loop -- re-injecting the
             frozen-base tap each iteration would let it accumulate
             and break the tap-immutability invariant).

        When ``spec.hyper_ports == ()`` the DockingGate call is a
        no-op and the output is exactly the inner-stack output
        (with the recurrence applied if ``spec.exit_gate=True``).
        When ``hyper_ports != ()`` the network is expected to have
        provided ``base_taps`` with ``len == len(hyper_ports)``;
        the gate produces a residual that is added once.
        """
        if self.spec.hyper_ports:
            if len(base_taps) != len(self.spec.hyper_ports):
                raise IndexError(
                    f"LegoBlockImpl({self.spec.name!r}) hyper_ports "
                    f"{self.spec.hyper_ports} requires len(base_taps) == "
                    f"{len(self.spec.hyper_ports)}; got {len(base_taps)}"
                )
            for idx, tap in enumerate(base_taps):
                if tap.shape[-1] != self.dim:
                    raise ValueError(
                        f"LegoBlockImpl({self.spec.name!r}) base_taps[{idx}] "
                        f"trailing dim {tap.shape[-1]} does not match "
                        f"self.dim {self.dim}"
                    )

        def inner_stack(h: Tensor) -> Tensor:
            for layer in self.inner:
                h = layer(h)
            return h

        if self.spec.exit_gate:
            h = self.exit.run(inner_stack, x)
        else:
            h = inner_stack(x)

        if self.spec.hyper_ports:
            h = h + self.gate(base_taps)
        return h

    def insert_is_function_preserving(self) -> bool:
        """Report whether the Lego is function-preserving at dock time.

        Reads the OWNER's live state via the weak back-reference that
        ``MaskedBlock.__init__`` registered on ``new``. We deliberately
        do NOT walk ``self._modules``: the parent wrapper is a parent,
        not a child, so it never appears there. Walking ``_modules``
        would silently return ``False`` for every docked Lego and the
        Phase 10 ``GrowthController`` would reject every candidate by
        mistake.

        Returns ``True`` when the parent MaskedBlock is at ``mask=0``
        AND its ``base`` is an ``IdentityBlock`` (the function-
        preserving insertion machine proven at
        evolutionai/mutation/operators/depth_add.py:79-81).
        """
        backref = getattr(self, "_parent_wrapper_ref", None)
        if backref is None:
            return False
        owner = backref()
        if owner is None:
            return False
        mask_val = getattr(owner, "_mask_val", None)
        base = getattr(owner, "base", None)
        if mask_val is None or base is None:
            return False
        return mask_val == 0.0 and type(base).__name__ == "IdentityBlock"

    @property
    def trainable_island(self) -> Iterator[nn.Parameter]:
        """Yield the parameters the upper-level training loop may update.

        Always yields the Lego's own inner-Block parameters (they are
        always trainable). Additionally yields the gate's parameters
        IFF ``spec.gate_type == "plastic"`` — a ``static`` gate's
        parameters are ``requires_grad=False`` and never belong to
        the island. Phase 9c adds the exit-gate ``alpha`` parameter
        when ``spec.exit_gate=True``; when ``exit_gate=False`` the
        exit submodule's ``alpha`` tensor has shape ``(0,)`` (no
        entries) and yields nothing.
        """
        for p in self.inner.parameters():
            yield p
        if self.spec.gate_type == GATE_PLASTIC:
            for p in self.gate.parameters():
                if p.requires_grad:
                    yield p
        if self.spec.exit_gate:
            for p in self.exit.parameters():
                if p.requires_grad:
                    yield p