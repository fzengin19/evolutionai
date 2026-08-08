import torch
import torch.nn as nn
import torch.nn.functional as F
from .run_config import RunConfig
from .block import Block
from .sinusoidal_positional_embedding import SinusoidalPositionalEmbedding
from .thalamic_gate import ThalamicGate
from .dendritic_pyramidal_attractor import soft_k_wta

VOCAB = 26112
ATTRACTOR_ARMS = {"attractor_pure_local", "attractor_vectorized"}

class TinyDecoderLM(nn.Module):
    """The Cortical Predictive Network (CPN) language model.
    
    Stacks Cortical Column Blocks (CCB) and features a Thalamic Gate modulated
    by deep-layer (L6 equivalent) feedback to filter expected inputs and
    maximize representation density.
    """

    def __init__(self, cfg: RunConfig, arm: str, ffn_hidden: int) -> None:
        super().__init__()
        self.arm = arm
        self.cfg = cfg
        self.embed = nn.Embedding(VOCAB, cfg.dim)
        self.pos = SinusoidalPositionalEmbedding(cfg.dim, cfg.seq_len)
        
        # Thalamocortical Gating Relay
        self.thalamic_gate = ThalamicGate(cfg.dim) if arm in ATTRACTOR_ARMS else None
        
        # Projection mapping deep layer context back to sensory input dimension
        self.feedback_proj = nn.Linear(cfg.pool_dim, cfg.dim, bias=False) if arm in ATTRACTOR_ARMS else None
        if self.feedback_proj is not None:
            self.feedback_proj.weight.requires_grad = False
            # Initialize with small random weights
            nn.init.normal_(self.feedback_proj.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            [
                Block(
                    cfg,
                    ffn_hidden=ffn_hidden,
                    use_attractor=(arm in ATTRACTOR_ARMS),
                )
                for i in range(cfg.layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, VOCAB, bias=False)
        self.apply(self.init_weights)
        self.lm_head.weight = self.embed.weight
        
        # Freeze non-BP weights
        if arm in ATTRACTOR_ARMS:
            for name, param in self.named_parameters():
                if "attractor.slow_gru" in name or "attractor.W_" in name or "feedback_proj" in name or "thalamic_gate" in name:
                    param.requires_grad = False

    @staticmethod
    def init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length = x.shape
        
        # 1. Raw embedding (sensory input without positional embeddings, std ~0.02)
        raw_embed = self.embed(x)
        
        # 2. Extract deep-layer feedback from the last block's attractor
        p = None
        if self.thalamic_gate is not None and len(self.blocks) > 0:
            last_att = self.blocks[-1].attractor
            if last_att is not None:
                # Retrieve the last chunked slow state as the context representation
                # and project it to the input sensory space
                with torch.no_grad():
                    # Compute basal drive to feed slow_gru and get causal context (using raw_embed)
                    V_basal = F.linear(raw_embed, last_att.W_basal) + last_att.activation_bias
                    V_basal_sparse, _ = soft_k_wta(V_basal, last_att.k, temperature=0.05)
                    
                    pad = (-length) % last_att.chunk
                    drive_padded = F.pad(V_basal_sparse, (0, 0, 0, pad)) if pad else V_basal_sparse
                    chunks = drive_padded.view(batch, -1, last_att.chunk, last_att.pool_dim).mean(dim=2)
                    slow, _ = last_att.slow_gru(chunks)
                    slow_causal = F.pad(slow[:, :-1], (0, 0, 1, 0))
                    
                    p_chunk = self.feedback_proj(slow_causal)
                    p = p_chunk.unsqueeze(2).expand(-1, -1, last_att.chunk, -1).reshape(batch, -1, self.cfg.dim)[:, :length]

        # 3. Apply Thalamic Gating to raw embeddings
        gated_embed = self.thalamic_gate(raw_embed, p) if self.thalamic_gate is not None else raw_embed
        
        # 4. Apply positional embedding to the gated representation
        h = self.pos(gated_embed)
        
        # 5. Forward through stacked CCB Blocks
        aux_terms = []
        for block in self.blocks:
            h, aux = block(h)
            aux_terms.append(aux)
            
        logits = self.lm_head(self.final_norm(h))
        aux_loss = torch.stack(aux_terms).mean()
        return logits, aux_loss

    def attractor_gate(self) -> float | None:
        for block in self.blocks:
            if block.attractor is not None:
                return block.attractor.gate_value()
        return None
