"""DeepNorm — residual-scaled pre-norm (Wang et al. 2022).

The residual stream is scaled by α (depth-dependent constant) before addition
to the sublayer output, and the sublayer's projection is rescaled with a
matching β at init. This lets very deep transformers (1000+ layers) train
without divergence.

For V0 with 4 layers, DeepNorm is an over-engineered choice and selection
should reject it — but having it in the kuark pool means the engine can
verify that empirically rather than us assuming.

We compute α and β from `n_layers` per the paper's "Post-LN" formula:
  α = (2 N)^(1/4),  β = (8 N)^(-1/4)
where N is the number of decoder-only blocks.
"""
from __future__ import annotations

import torch
from torch import nn

from mind.model.primitives import RMSNorm


class DeepNormStrategy(nn.Module):
    def __init__(
        self,
        dim: int,
        attn: nn.Module,
        ffn: nn.Module,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(dim)
        self.norm_ffn = RMSNorm(dim)
        self.attn = attn
        self.ffn = ffn
        # Decoder-only scaling (Post-LN form from Wang et al. 2022, Table 1).
        self.alpha = float((2 * n_layers) ** 0.25)
        self.beta = float((8 * n_layers) ** -0.25)
        # The β init rescales linear weights in attn/ffn; we apply it here
        # rather than reaching inside the sub-modules (which would tightly
        # couple this strategy to attention/ffn internals).
        for m in list(attn.modules()) + list(ffn.modules()):
            if isinstance(m, nn.Linear):
                with torch.no_grad():
                    m.weight.mul_(self.beta)

    def forward(self, x: torch.Tensor, position) -> torch.Tensor:
        x = self.norm_attn(self.alpha * x + self.attn(x, position))
        x = self.norm_ffn(self.alpha * x + self.ffn(x))
        return x
