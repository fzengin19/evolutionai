"""Top-level MindModel.

Composition: token embedding → N×Block → final RMSNorm → tied lm_head.

`tied_embeddings=True` means logits are computed as `x @ tok_embed.weight.T`
without a separate lm_head parameter. This makes the embedding (3.34M) the
sole embedding-side cost.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from mind.model.block import Block
from mind.model.cross_layer import build_cross_connection
from mind.model.primitives import RMSNorm


class MindModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int,
        n_layers: int,
        n_heads: int,
        head_dim: int,
        ffn_mult: int,
        max_seq_len: int,
        tied_embeddings: bool = True,
        position_kind: str = "kerple",
        attention_kind: str = "softmax",
        ffn_kind: str = "swiglu",
        norm_kind: str = "pre_rms",
        cross_layer_kind: str = "none",
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.tied_embeddings = tied_embeddings

        self.tok_embed = nn.Embedding(vocab_size, dim)
        ffn_hidden = dim * ffn_mult

        self.blocks = nn.ModuleList([
            Block(
                dim=dim,
                n_heads=n_heads,
                head_dim=head_dim,
                ffn_hidden=ffn_hidden,
                max_seq_len=max_seq_len,
                position_kind=position_kind,
                attention_kind=attention_kind,
                ffn_kind=ffn_kind,
                norm_kind=norm_kind,
                cross_layer_kind=cross_layer_kind,
                n_layers_hint=n_layers,
                layer_idx=i,
            )
            for i in range(n_layers)
        ])
        # Cross-connections run BEFORE the corresponding block. Default is
        # `none` is a zero-param pass-through. Topology mutations swap
        # individual slots for SingleSkip, MultiSkip, or HyperConnection.
        self.cross_connections = nn.ModuleList([
            build_cross_connection(cross_layer_kind, dim=dim, layer_idx=i)
            for i in range(n_layers)
        ])
        self.final_norm = RMSNorm(dim)

        if not tied_embeddings:
            self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        else:
            self.lm_head = None  # type: ignore[assignment]

        self._init_weights()

    def _init_weights(self) -> None:
        # Top-level init owns only embedding/lm_head. Blocks initialise their
        # own linears so topology-specific identity/zero init cannot be clobbered.
        nn.init.normal_(self.tok_embed.weight, mean=0.0, std=0.02)
        if not self.tied_embeddings and self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (b, s) int64. Returns logits (b, s, vocab_size)."""
        x = self.tok_embed(tokens)
        prior: list[torch.Tensor] = []
        for i, block in enumerate(self.blocks):
            x = self.cross_connections[i](x, prior)
            x = block(x)
            prior.append(x)
        x = self.final_norm(x)
        weight = self.tok_embed.weight if self.tied_embeddings else self.lm_head.weight
        return x @ weight.to(dtype=x.dtype).T

    def step_ramp(self, ramp_steps: int) -> None:
        """Advance every active MSG wrapper by one ramp step.

        **No live caller today.** `mind/evolution/probe.py` already advances
        the single active MaskedBlock/MaskedCross per probe step via the
        wrapper's own `step_mask(ramp_steps)`; current tournament shape only
        has one wrap at a time, so this model-level helper is a no-op for
        them. Kept as the canonical API surface for future multi-wrap
        scenarios (e.g. promotion probe running base + new wrap concurrently)
        — adding a caller from probe.py would double-advance the mask and
        break MSG byte-exact invariants. Verified in Remediation §3.A3.
        """
        for block in self.blocks:
            if hasattr(block, "step_mask"):
                block.step_mask(ramp_steps)
        for cc in self.cross_connections:
            if hasattr(cc, "step_mask"):
                cc.step_mask(ramp_steps)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def kuark_summary(self) -> dict[str, Any]:
        """Returns a flat summary of axis choices across all layers."""
        configs = []
        for i, block in enumerate(self.blocks):
            cfg = dict(block.kuark_config)
            if hasattr(self, "cross_connections") and i < len(self.cross_connections):
                cross = self.cross_connections[i]
                if hasattr(cross, "new"):
                    cross = cross.new
                cfg["cross_layer"] = getattr(cross, "kuark_kind", cfg.get("cross_layer", "none"))
            configs.append(cfg)
        uniform: dict[str, str | None] = {}
        for axis in ("position", "attention", "ffn", "norm", "cross_layer"):
            values = {c[axis] for c in configs}
            uniform[axis] = configs[0][axis] if len(values) == 1 else None  # type: ignore[assignment]
        return {
            "n_layers": len(configs),
            "uniform": uniform,
            "per_layer": configs,
        }
