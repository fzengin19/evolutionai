"""mind.model — Kuark-based modular transformer components.

Exports the public API for the five-axis evolutionary architecture system:
    - primitives: shared low-level modules (RMSNorm)
    - attention/: attention mechanism variants (softmax, relu2, differential, sigmoid)
    - position/: position encoding variants (kerple, rope, latent, nope)
    - ffn/: feed-forward network variants (swiglu, geglu, vanilla, relu2_ffn)
    - norm/: normalization placement strategies (pre_rms, post_rms, sandwich, deep)
    - block: composing one option from each axis
    - cross_layer: cross-layer connection variants
    - masked_block: MSG function-preserving block swap wrapper
    - mind_model: top-level V0 seed model

See MIND_V2_MASTER_PLAN.md §11 for the canonical structure.
"""
from __future__ import annotations

import sys
import importlib

__all__ = [
    "Block",
    "MindModel",
    "MaskedBlock",
    "MaskedCross",
    "cross_layer",
    "primitives",
    "attention",
    "position",
    "ffn",
    "norm",
]


def __getattr__(name: str):
    if name in __all__:
        if name in ("attention", "position", "ffn", "norm"):
            return importlib.import_module(f"mind.model.{name}")
        if name in ("cross_layer", "primitives"):
            return importlib.import_module(f"mind.model.{name}")
        if name == "Block":
            from mind.model.block import Block
            return Block
        if name == "MindModel":
            from mind.model.mind_model import MindModel
            return MindModel
        if name == "MaskedBlock":
            from mind.model.masked_block import MaskedBlock
            return MaskedBlock
        if name == "MaskedCross":
            from mind.model.masked_cross import MaskedCross
            return MaskedCross
    raise AttributeError(f"module 'mind.model' has no attribute {name!r}")
