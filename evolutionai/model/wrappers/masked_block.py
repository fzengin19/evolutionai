"""MaskedBlock: MSG wrapper around a transformer ``Block``.

Plan §3.4 — eski `_archive/mind/model/masked_block.py` kanitlanmis form.
Iki modulu birlikte tutar (``base`` + ``new``) ve ``(1-mask)*base + mask*new``
harmani uygular.

Function-preserving contract (plan §5.0 #2): ``mask=0`` ⇒ output byte-exact
``base(x)``. ``mask=1`` ⇒ output = ``new(x)``. Arada harman.

Phase 9b delta: ``forward(x, base_taps=())`` accepts an optional
``base_taps`` sequence. The wrapper forwards it to ``self.new`` ONLY
when ``self.new`` is a ``LegoBlock`` (Phase 9b hyper-coupling carrier);
plain ``Block`` instances are called as ``self.new(x)`` and ignore the
extra argument. The wrapper itself never consumes ``base_taps`` —
the slicing / dock-position-bound validation lives in
``MindNetwork.forward``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch.nn as nn
from torch import Tensor

from evolutionai.core.interfaces.lego import LegoBlock
from evolutionai.model.block import Block
from evolutionai.model.wrappers.base import MaskWrapper

__all__ = ["MaskedBlock"]

_AXIS_ATTRS: tuple[str, ...] = ("position", "attention", "ffn", "norm", "cross")


def _resolve_axis_on_new(new: nn.Module, name: str) -> nn.Module | Tensor | None:
    """Resolve an axis attribute on the ``new`` branch of a MaskedBlock.

    ``new`` may be a plain ``Block`` (which carries the axis modules
    directly) or a ``LegoBlockImpl`` (which carries them on
    ``inner[0]``). The function returns the resolved module / tensor,
    or ``None`` when the axis is not present.
    """
    attr = getattr(new, name, None)
    if isinstance(attr, (nn.Module, Tensor)):
        return attr
    inner = getattr(new, "inner", None)
    if inner is not None and len(inner) > 0:
        attr = getattr(inner[0], name, None)
        if isinstance(attr, (nn.Module, Tensor)):
            return attr
    return None


def _call_new(new: nn.Module, x: Tensor, base_taps: Sequence[Tensor]) -> Tensor:
    """Dispatch ``self.new(x[, base_taps])`` based on ``new``'s type.

    Lego subclasses (``LegoBlock``) accept ``base_taps``; plain
    ``Block`` does not. The dispatch is by ``isinstance(new, LegoBlock)``
    — the LegoBlock ABC is the contract that signals hyper-coupling
    support.
    """
    if isinstance(new, LegoBlock):
        return new(x, base_taps)
    return new(x)


class MaskedBlock(MaskWrapper):
    """MSG wrapper: holds ``base`` + ``new`` Blocks and blends by scalar mask.

    Block.forward no longer accepts a ``prior`` argument (plan section
    A.7 B4: single cross channel owned by MindNetwork.cross_connections),
    so the wrapper matches the block signature: ``forward(x)``.

    Phase 9b: ``forward(x, base_taps=())`` also accepts a
    ``base_taps`` sequence. When ``self.new`` is a ``LegoBlock`` the
    wrapper forwards the taps; when it is a plain ``Block`` the
    taps are ignored (the Block signature does not have a
    ``base_taps`` parameter).

    Axis attributes (``position``, ``attention``, ``ffn``, ``norm``,
    ``cross``) proxy to ``self.new`` (the active mutation target). The
    ``base`` is also introspectable via ``self.base`` for probes that
    want to reason about the pre-mutation config.
    """

    def __init__(
        self,
        base: Block,
        new: Block,
        *,
        learnable_gate: bool = False,
        gate_init: float = 1e-4,
    ) -> None:
        super().__init__(
            base, new, learnable_gate=learnable_gate, gate_init=gate_init
        )
        # Phase 9a: hand the ``new`` branch a weak back-reference to
        # the parent wrapper so ``LegoBlockImpl.insert_is_function_preserving``
        # can inspect the live ``_mask_val`` and ``base`` of its OWNER
        # (not its own ``_modules``, where the parent never appears as
        # a child). Without this, the function-preserving probe would
        # silently return ``False`` for every Lego and the Phase 10
        # GrowthController would reject every candidate by mistake.
        try:
            import weakref

            setattr(new, "_parent_wrapper_ref", weakref.ref(self))
        except (TypeError, AttributeError):
            pass

    def forward(
        self,
        x: Tensor,
        base_taps: Sequence[Tensor] = (),
    ) -> Tensor:
        # Gate the CALLS, not just the output: at a committed mask only the live
        # branch is run (mask==0 -> base, mask==1 -> new), so the dormant branch's
        # full forward is skipped -- the ~2x compute saving on a committed stack.
        # Only the docking ramp (0<mask<1) needs both for the blend.
        # Output-equivalence note: this skips the dormant branch's forward
        # entirely, so it is byte-identical only while the axes are deterministic
        # (no dropout / stateful axis advancing RNG in the skipped branch). Today
        # they are (softmax attention dropout_p=0.0). If a stateful axis is added,
        # its skipped-branch state advance must be reproduced or this breaks.
        # A learnable-gate dock ALWAYS runs both branches and blends
        # through the live gate Parameter (§C.2): the committed gate sits
        # at ~1e-4 (strictly inside (0, 1)), so there is no committed
        # single-branch fast-path, and the blend is what carries gradient
        # to the gate. The ``_mask_val`` fast-paths below stay for plain
        # (non-gated) wrappers -- a committed mask of exactly 0 / 1 skips
        # the dormant branch's forward (the ~2x compute saving).
        if not self._learnable_gate:
            if self._mask_val == 0.0:
                return self.base(x)
            if self._mask_val == 1.0:
                return _call_new(self.new, x, base_taps)
        base_out = self.base(x)
        new_out = _call_new(self.new, x, base_taps)
        return self.blend(base_out, new_out)

    def __getattr__(self, name: str) -> nn.Module | Tensor:
        if name in _AXIS_ATTRS:
            modules = self.__dict__.get("_modules")
            new = modules.get("new") if modules is not None else None
            if new is not None:
                attr = _resolve_axis_on_new(new, name)
                if attr is not None:
                    return attr
        return super().__getattr__(name)