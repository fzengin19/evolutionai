"""Runtime-switchable causal/bidirectional softmax attention, injected as an axis.

The masked-diffusion objective needs a FULLY BIDIRECTIONAL attention mask
while the autoregressive objective needs the usual causal one -- on the
SAME weights, switched per forward pass. ``BaseAttention`` already
documents the hook for this ("the hook is preserved so a non-causal axis
can opt out"): it reads ``self.is_causal`` at forward time and forwards it
to ``_attend``. This module subclasses ``SoftmaxAttention`` and turns that
class-level constant into a per-instance switch.

Nothing under ``evolutionai/`` is modified or monkey-patched: the subclass
is registered under a NEW axis kind in a private registry composite that
the experiment injects into ``ModelBuilder`` (plan section 3.9-A:
SUBCLASS or INJECT, the experiment is the caller).

TRAP GUARDED HERE: ``ModelBuilder._effective_registry`` silently falls
back to the DEFAULT registry when the injected one does not answer
``has()`` for every referenced kind -- which would give both A/B arms
plain causal softmax and a guaranteed-flat comparison with no error
raised. ``DualAxisRegistry.has`` therefore routes to the family
registries instead of the (empty) composite ``_ctors`` dict, and
``check_modes.py`` proves the switch is live at runtime.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from evolutionai.core.interfaces.axes import (
    AttentionAxis,
    CrossConnection,
    FFNAxis,
    NormStrategy,
    PositionEncoding,
)
from evolutionai.model.axes.attention.softmax import SoftmaxAttention
from evolutionai.model.registry import AxisRegistry

__all__ = [
    "DUAL_ATTENTION_KIND",
    "DualAxisRegistry",
    "DualModeAttention",
    "count_dual_attention",
    "set_attention_mode",
]

DUAL_ATTENTION_KIND = "softmax_dual_mode"


class DualModeAttention(SoftmaxAttention):
    """Softmax attention whose causal mask is switchable per forward pass.

    ``is_causal`` is a class attribute on ``BaseAttention``; assigning it
    on the instance shadows the class default without touching the base
    class, so other models built from ``evolutionai`` are unaffected.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.is_causal = True


class DualAxisRegistry(AxisRegistry):
    """Composite registry that adds ``softmax_dual_mode`` to the five families.

    Each family registry is built fresh from ``AxisRegistry.<family>()``
    (those factories return NEW instances), so registering the extra
    attention kind cannot leak into the process-wide default composite.
    """

    def __init__(self) -> None:
        AxisRegistry.__init__(self)
        self._position = AxisRegistry.position()
        self._attention = AxisRegistry.attention()
        self._attention.register(DUAL_ATTENTION_KIND, DualModeAttention)
        self._ffn = AxisRegistry.ffn()
        self._norm = AxisRegistry.norm()
        self._cross = AxisRegistry.cross()

    def _families(self) -> tuple[AxisRegistry, ...]:
        return (self._position, self._attention, self._ffn, self._norm, self._cross)

    def has(self, kind: str) -> bool:
        """Answer for EVERY family -- the builder's fallback check calls this."""
        return any(family.has(kind) for family in self._families())

    def build_position(self, kind: str, **kwargs: Any) -> PositionEncoding:
        return self._position.build_position(kind, **kwargs)

    def build_attention(self, kind: str, **kwargs: Any) -> AttentionAxis:
        return self._attention.build_attention(kind, **kwargs)

    def build_ffn(self, kind: str, **kwargs: Any) -> FFNAxis:
        return self._ffn.build_ffn(kind, **kwargs)

    def build_norm(self, kind: str, **kwargs: Any) -> NormStrategy:
        return self._norm.build_norm(kind, **kwargs)

    def build_cross(self, kind: str, **kwargs: Any) -> CrossConnection:
        return self._cross.build_cross(kind, **kwargs)


def count_dual_attention(net: nn.Module) -> int:
    """Return how many switchable attention modules ``net`` contains."""
    return sum(1 for module in net.modules() if isinstance(module, DualModeAttention))


def set_attention_mode(net: nn.Module, *, bidirectional: bool) -> int:
    """Flip every switchable attention module; return how many were flipped.

    Raises ``RuntimeError`` when the network contains none -- that is the
    silent-registry-fallback failure mode, and it must be loud.
    """
    flipped = 0
    for module in net.modules():
        if isinstance(module, DualModeAttention):
            module.is_causal = not bidirectional
            flipped += 1
    if flipped == 0:
        raise RuntimeError(
            "no DualModeAttention in this network: the injected registry was "
            "ignored (ModelBuilder fell back to the default causal softmax). "
            "The A/B would be silently flat -- refusing to continue."
        )
    return flipped
