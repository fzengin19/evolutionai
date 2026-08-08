import torch
import torch.nn as nn
from .causal_self_attention import CausalSelfAttention
from .dendritic_pyramidal_attractor import DendriticPyramidalAttractor
from .run_config import RunConfig

class Block(nn.Module):
    def __init__(self, cfg: RunConfig, *, ffn_hidden: int, use_attractor: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.dim)
        self.attn = CausalSelfAttention(cfg.dim, cfg.heads, cfg.seq_len)
        self.norm2 = nn.LayerNorm(cfg.dim)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.dim, ffn_hidden),
            nn.GELU(),
            nn.Linear(ffn_hidden, cfg.dim),
        )
        self.attractor = (
            DendriticPyramidalAttractor(
                cfg.dim,
                cfg.pool_dim,
                cfg.attractor_chunk,
                k=cfg.k_wta,
                alpha=0.5,
                gamma=2.0,
            )
            if use_attractor
            else None
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normed = self.norm1(x)
        attn_out = self.attn(normed)
        if self.attractor is not None:
            attract_out, aux = self.attractor(normed)
            x = x + attn_out + attract_out
        else:
            x = x + attn_out
            aux = x.new_zeros(())
        x = x + self.ffn(self.norm2(x))
        return x, aux
