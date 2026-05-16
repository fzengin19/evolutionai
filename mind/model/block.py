"""Transformer block — composes one option from each of 5 axes.

Master plan §11.1: "Yeni eksen seçeneği eklemek bu dosyanın signature'ını
değiştirmez; sadece ilgili alt-klasöre yeni dosya eklenir, dispatcher onu
bulur." We meet that requirement with a tiny constructor-registry per axis.

For Faz 4 the dispatcher accepts all 16 (4 axes × 4 options) kuark
configurations. Cross-layer axis stays at `none` for V0; the other three
options (single skip, multi skip, hyper-connection) arrive in Faz 11 and
plug into the same dispatcher pattern.
"""
from __future__ import annotations

from typing import Any, Callable

import torch
from torch import nn


# ---------- per-axis constructor maps ----------


def _build_position(kind: str, n_heads: int, max_seq_len: int, head_dim: int) -> nn.Module:
    if kind == "kerple":
        from mind.model.position.kerple import KerplePositionBias
        return KerplePositionBias(n_heads, max_seq_len)
    if kind == "rope":
        from mind.model.position.rope import RoPEPosition
        return RoPEPosition(n_heads, max_seq_len, head_dim)
    if kind == "nope":
        from mind.model.position.nope import NoPEPosition
        return NoPEPosition(n_heads, max_seq_len)
    if kind == "latent":
        from mind.model.position.latent import LatentPosition
        return LatentPosition(n_heads, max_seq_len, head_dim)
    raise ValueError(f"position_kind={kind!r} not registered")


def _build_attention(
    kind: str,
    dim: int,
    n_heads: int,
    head_dim: int,
    *,
    layer_idx: int = 0,
    depth: int = 1,
) -> nn.Module:
    if kind == "softmax":
        from mind.model.attention.softmax import SoftmaxAttention
        return SoftmaxAttention(dim, n_heads, head_dim)
    if kind == "relu2":
        from mind.model.attention.relu2 import ReLU2Attention
        return ReLU2Attention(dim, n_heads, head_dim)
    if kind == "differential":
        from mind.model.attention.differential import DifferentialAttention
        return DifferentialAttention(dim, n_heads, head_dim, layer_idx=layer_idx, depth=depth)
    if kind == "sigmoid":
        from mind.model.attention.sigmoid import SigmoidAttention
        return SigmoidAttention(dim, n_heads, head_dim)
    raise ValueError(f"attention_kind={kind!r} not registered")


def _build_ffn(kind: str, dim: int, ffn_hidden: int) -> nn.Module:
    if kind == "swiglu":
        from mind.model.ffn.swiglu import SwiGLU
        return SwiGLU(dim, ffn_hidden)
    if kind == "geglu":
        from mind.model.ffn.geglu import GeGLU
        return GeGLU(dim, ffn_hidden)
    if kind == "vanilla":
        from mind.model.ffn.vanilla import VanillaMLP
        return VanillaMLP(dim, ffn_hidden)
    if kind == "relu2_ffn":
        from mind.model.ffn.relu2_ffn import ReLU2FFN
        return ReLU2FFN(dim, ffn_hidden)
    raise ValueError(f"ffn_kind={kind!r} not registered")


def _build_norm_strategy(
    kind: str, dim: int, attn: nn.Module, ffn: nn.Module, n_layers: int
) -> nn.Module:
    if kind == "pre_rms":
        from mind.model.norm.pre_rms import PreRMSStrategy
        return PreRMSStrategy(dim, attn, ffn)
    if kind == "post_rms":
        from mind.model.norm.post_rms import PostRMSStrategy
        return PostRMSStrategy(dim, attn, ffn)
    if kind == "sandwich":
        from mind.model.norm.sandwich import SandwichStrategy
        return SandwichStrategy(dim, attn, ffn)
    if kind == "deep":
        from mind.model.norm.deep import DeepNormStrategy
        return DeepNormStrategy(dim, attn, ffn, n_layers=n_layers)
    raise ValueError(f"norm_kind={kind!r} not registered")


# ---------- Block ----------


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        ffn_hidden: int,
        max_seq_len: int,
        position_kind: str = "kerple",
        attention_kind: str = "softmax",
        ffn_kind: str = "swiglu",
        norm_kind: str = "pre_rms",
        cross_layer_kind: str = "none",
        n_layers_hint: int = 4,
        layer_idx: int = 0,
    ) -> None:
        super().__init__()
        self.kuark_config = {
            "position": position_kind,
            "attention": attention_kind,
            "ffn": ffn_kind,
            "norm": norm_kind,
            "cross_layer": cross_layer_kind,
        }

        self.pos = _build_position(position_kind, n_heads, max_seq_len, head_dim)
        attn = _build_attention(
            attention_kind,
            dim,
            n_heads,
            head_dim,
            layer_idx=layer_idx,
            depth=n_layers_hint,
        )
        ffn = _build_ffn(ffn_kind, dim, ffn_hidden)
        self.strategy = _build_norm_strategy(
            norm_kind, dim, attn, ffn, n_layers=n_layers_hint
        )
        self._init_local_linears()

        # cross_layer wiring lives on MindModel.cross_connections[i] (Faz 11);
        # the kind is recorded in kuark_config above and the actual module is
        # constructed by build_cross_connection at MindModel.__init__ time.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.strategy(x, self.pos)

    def _init_local_linears(self) -> None:
        """Block-local standard init for all ordinary Linear modules."""
        for module in self.modules():
            if isinstance(module, nn.Linear) and not getattr(module, "_custom_init", False):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)


# ---------- public registry helpers (used by atom_swap, web UI) ----------


AXES: dict[str, tuple[str, ...]] = {
    "position": ("kerple", "rope", "nope", "latent"),
    "attention": ("softmax", "relu2", "differential", "sigmoid"),
    "ffn": ("swiglu", "geglu", "vanilla", "relu2_ffn"),
    "norm": ("pre_rms", "post_rms", "sandwich", "deep"),
    "cross_layer": ("none", "single_skip", "multi_skip", "hyper"),
}


def all_axis_options(axis: str) -> tuple[str, ...]:
    return AXES[axis]
