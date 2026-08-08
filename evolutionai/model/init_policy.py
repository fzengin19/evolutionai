"""Base weight init policy: GPT-2 style + residual-writer downscale (plan F0-2).

Archive-proven recipe for a fresh base: every Linear inside the block
attention/ffn axes gets ``N(0, 0.02)`` weights and zero biases, then the
projections that WRITE INTO THE RESIDUAL STREAM (attention ``out`` /
``out_proj``, FFN ``w2``/``w3``) are downscaled by ``1/sqrt(2*n_layers)``
so residual variance stays bounded with depth. The residual writers are
resolved through an explicit per-axis-kind inventory that raises on an
unclassified kind -- a new axis cannot silently escape the policy.

Applied ONLY on the fresh-build path (the shared base builder in the
composition root calls it). Deliberately NOT part of ``ModelBuilder.build``:
the record-rebuild, snapshot-restore, and growth/dock paths must never pass
through it, so function-preserving identity/zero inits of docked blocks
stay byte-exact. Norm, position, and cross axes are never touched (the
hyper cross encodes its identity contract in its own init).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from evolutionai.model.axes.attention.base import BaseAttention
from evolutionai.model.axes.attention.mamba import MambaAttention
from evolutionai.model.axes.attention.mamba2 import Mamba2Attention
from evolutionai.model.axes.ffn.geglu import GeGLUFFN
from evolutionai.model.axes.ffn.relu2_ffn import ReLU2FFN
from evolutionai.model.axes.ffn.swiglu import SwiGLUFFN
from evolutionai.model.axes.ffn.vanilla import VanillaFFN
from evolutionai.model.block import Block

__all__ = ["INIT_STD", "apply_base_init", "residual_writer_names"]

INIT_STD = 0.02

# Residual-writer inventory per axis kind. Exact-type entries win over the
# subclass fallback (all bilinear attention kinds inherit BaseAttention's
# ``out``; the SSM kinds own a distinct ``out_proj``).
_ATTENTION_WRITERS: dict[type, tuple[str, ...]] = {
    MambaAttention: ("out_proj",),
    Mamba2Attention: ("out_proj",),
    BaseAttention: ("out",),
}
_FFN_WRITERS: dict[type, tuple[str, ...]] = {
    VanillaFFN: ("w2",),
    ReLU2FFN: ("w2",),
    SwiGLUFFN: ("w3",),
    GeGLUFFN: ("w3",),
}


def _resolve_writers(axis: nn.Module, table: dict[type, tuple[str, ...]], axis_name: str) -> tuple[str, ...]:
    for cls, attrs in table.items():
        if type(axis) is cls:
            return attrs
    for cls, attrs in table.items():
        if isinstance(axis, cls):
            return attrs
    raise ValueError(
        f"unclassified {axis_name} axis {type(axis).__name__}: add it to the "
        "residual-writer inventory in init_policy before using it in a fresh base"
    )


def residual_writer_names(block: Block) -> tuple[str, ...]:
    """Module names (relative to ``block``) of every residual-writing Linear."""
    attn = _resolve_writers(block.attention, _ATTENTION_WRITERS, "attention")
    ffn = _resolve_writers(block.ffn, _FFN_WRITERS, "ffn")
    return tuple(f"attention.{a}" for a in attn) + tuple(f"ffn.{a}" for a in ffn)


@torch.no_grad()
def apply_base_init(net: nn.Module, n_layers: int) -> None:
    """Re-initialise every plain ``Block`` in ``net`` for a fresh base.

    ``n_layers`` is the depth used in the ``1/sqrt(2*n_layers)`` residual
    downscale (pass the base depth, not the module count -- each layer holds
    a MaskedBlock with two Block instances and both get the same policy).
    """
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    downscale = 1.0 / math.sqrt(2.0 * float(n_layers))
    for block in (m for m in net.modules() if isinstance(m, Block)):
        writers = set(residual_writer_names(block))
        seen: set[str] = set()
        for axis_name in ("attention", "ffn"):
            axis = getattr(block, axis_name)
            for name, mod in axis.named_modules(prefix=axis_name):
                if not isinstance(mod, nn.Linear):
                    continue
                nn.init.normal_(mod.weight, mean=0.0, std=INIT_STD)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
                if name in writers:
                    mod.weight.mul_(downscale)
                    seen.add(name)
        missing = writers - seen
        if missing:
            raise ValueError(
                f"residual writers {sorted(missing)} not found as Linear modules "
                f"in {type(block).__name__}; the inventory is out of date"
            )
