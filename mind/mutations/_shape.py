"""Shared block-shape helpers used by multiple mutation modules.

Originally these lived in `atom_swap.py` and were re-imported by `micro.py`
and `macro_depth.py`. With Faz 12 width mutations coming online, a fourth
module would import from atom_swap — relocating now to a small shared utility
keeps the dependency graph flat.
"""
from __future__ import annotations

from torch import nn

from mind.model.block import Block


def first_param_device(module: nn.Module):
    """Device of the first parameter (or None if module has no params)."""
    for p in module.parameters():
        return p.device
    return None


def infer_block_shape(block: Block, model) -> dict:
    """Recover the constructor kwargs a block was built with.

    Reads shapes off the live weight matrices rather than caching them, so a
    width mutation that rebuilds the block with a different ffn_hidden is
    visible to the next enumerator pass.
    """
    attn = block.strategy.attn
    ffn = block.strategy.ffn
    n_heads = attn.n_heads
    head_dim = attn.head_dim
    inner = attn.q_proj.weight.shape[0]
    dim = attn.q_proj.weight.shape[1]
    if hasattr(ffn, "gate_proj"):
        ffn_hidden = ffn.gate_proj.weight.shape[0]
    else:
        ffn_hidden = ffn.up_proj.weight.shape[0]
    assert inner == n_heads * head_dim, "inconsistent attn projection shape"
    return {
        "dim": dim,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "ffn_hidden": ffn_hidden,
        "max_seq_len": block.pos.max_seq_len,
        "n_layers_hint": len(model.blocks),
    }
